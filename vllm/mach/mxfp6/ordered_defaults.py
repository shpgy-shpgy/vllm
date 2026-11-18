# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve the original Ordered GDN model-scoped default."""

import os

import torch

from vllm import envs


def needs_page_scratch(config, state_dtype: torch.dtype) -> bool:
    """Reserve W4 metadata in the planned state page for the FP32 4B route."""
    if envs.VLLM_MACH_MXFP8_4B_GDN_FULL or state_dtype != torch.float32:
        return False
    raw = os.getenv("VLLM_MACH_GDN_ORDERED")
    if raw is not None:
        if raw != "1":
            return False
    elif (
        not config.use_v2_model_runner
        or config.speculative_config is not None
        or config.lora_config is not None
        or envs.VLLM_MACH_GDN_PERSISTENT
        or envs.VLLM_MACH_GDN_BA_OVERLAP
        or config.kernel_config.linear_backend not in ("mxfp6_sm120", "mxfp6-sm120")
    ):
        return False
    if config.model_config is None or not torch.cuda.is_available():
        return False
    hf = config.model_config.hf_text_config
    return bool(
        config.parallel_config.tensor_parallel_size == 1
        and getattr(hf, "model_type", None) == "qwen3_5_text"
        and getattr(hf, "hidden_size", None) == 2560
        and getattr(hf, "linear_num_key_heads", None) == 16
        and getattr(hf, "linear_num_value_heads", None) == 32
        and getattr(hf, "linear_key_head_dim", None) == 128
        and getattr(hf, "linear_value_head_dim", None) == 128
        and torch.cuda.get_device_capability() == (12, 0)
    )


def _ordered_gdn_auto_eligible(model, config) -> bool:
    """Check whether the model matches the safe Ordered GDN auto target."""
    if (
        not config.use_v2_model_runner
        or config.speculative_config is not None
        or config.lora_config is not None
        or envs.VLLM_MACH_GDN_PERSISTENT
        or envs.VLLM_MACH_GDN_BA_OVERLAP
    ):
        return False
    if getattr(config.kernel_config, "linear_backend", None) not in (
        "mxfp6_sm120",
        "mxfp6-sm120",
    ):
        return False

    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )

        from . import ordered_gdn

        layers = [
            layer
            for layer in model.modules()
            if isinstance(layer, QwenGatedDeltaNetAttention)
        ]
        if not layers or not all(
            ordered_gdn._eligible_layer(layer) for layer in layers
        ):
            return False
        device = layers[0].A_log.device
        return (
            device.type == "cuda"
            and all(layer.A_log.device == device for layer in layers)
            and torch.cuda.get_device_capability(device) == (12, 0)
        )
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        return False


def _ordered_gdn_enabled(model, config) -> bool:
    """Resolve explicit overrides before the model-specific default."""
    if envs.VLLM_MACH_MXFP8_4B_GDN_FULL:
        if (
            not config.use_v2_model_runner
            or config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.pipeline_parallel_size != 1
            or config.cache_config.enable_prefix_caching
            or config.cache_config.use_replayssm
            or config.cache_config.mamba_cache_mode != "none"
            or config.kv_transfer_config is not None
            or getattr(config.cache_config, "kv_offloading_size", None)
            or getattr(config.model_config, "cpu_offload_gb", 0)
            or getattr(config.model_config, "enable_sleep_mode", False)
        ):
            raise ValueError(
                "4B full ordered GDN requires V2 TP1 without state sharing/offload"
            )
        return True
    raw = os.getenv("VLLM_MACH_GDN_ORDERED")
    if raw is not None:
        return raw == "1"
    return _ordered_gdn_auto_eligible(model, config)
