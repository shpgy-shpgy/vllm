# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Automatic model-scoped MXFP8 defaults."""

import importlib.util
import os

import torch

from vllm import envs
from vllm.logger import init_logger


def model_size(cfg):
    mc, pc = cfg.model_config, cfg.parallel_config
    if (
        mc is None
        or not cfg.use_v2_model_runner
        or cfg.speculative_config is not None
        or cfg.lora_config is not None
        or any(
            getattr(pc, k, 1) != 1
            for k in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        )
        or getattr(pc, "enable_dbo", False)
        or getattr(pc, "use_ubatching", False)
        or getattr(mc, "cpu_offload_gb", 0)
        or getattr(mc, "enable_sleep_mode", False)
        or cfg.kernel_config.linear_backend not in ("auto", "flashinfer_cutlass")
        or mc.dtype != torch.bfloat16
        or mc.quantization != "compressed-tensors"
    ):
        return None
    hf = mc.hf_text_config
    quant = getattr(mc.hf_config, "quantization_config", None)
    if not isinstance(quant, dict) or quant.get("format") != "mxfp8-quantized":
        return None
    groups = quant.get("config_groups", {})
    if not groups or any(
        group.get("weights", {}).get("num_bits") != 8
        or group.get("weights", {}).get("group_size") != 32
        or group.get("weights", {}).get("type") != "float"
        for group in groups.values()
    ):
        return None
    if getattr(hf, "model_type", None) != "qwen3_5_text":
        return None
    shape = tuple(
        getattr(hf, k, None)
        for k in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
        )
    )
    if shape == (2048, 6144, 24):
        return "2b"
    if shape == (2560, 9216, 32):
        return "4b"
    if shape == (1024, 3584, 24):
        return "0.8b"
    return None


def _two_b_bf16_gdn_profile(cfg):
    cache = getattr(cfg, "cache_config", None)
    scheduler = getattr(cfg, "scheduler_config", None)
    attention = getattr(cfg, "attention_config", None)
    backend = getattr(attention, "backend", None)
    return (
        getattr(cache, "mamba_ssm_cache_dtype", None) == "bfloat16"
        and getattr(cache, "mamba_cache_dtype", None) in ("auto", "bfloat16")
        and getattr(cache, "cache_dtype", None) in ("auto", "bfloat16")
        and getattr(cache, "mamba_cache_mode", None) == "none"
        and getattr(cache, "enable_prefix_caching", True) is False
        and not getattr(cache, "use_replayssm", False)
        and getattr(cache, "kv_offloading_size", None) in (None, 0)
        and getattr(cache, "num_gpu_blocks_override", None) is None
        and getattr(cfg, "kv_transfer_config", None) is None
        and getattr(scheduler, "max_num_seqs", None) == 64
        and getattr(backend, "name", None) == "FLASHINFER"
        and not getattr(attention, "backend_per_kind", {})
        and all(
            os.getenv(name) != "0"
            for name in (
                "VLLM_MACH_MXFP8_2B_GDN_ORDERED",
                "VLLM_MACH_MXFP8_2B_GDN_MIXED",
            )
        )
    )


def two_b_ba_enabled(config):
    model = config.model_config
    hf = model.hf_text_config if model else None
    return bool(
        envs.VLLM_MACH_MXFP8_2B_BA
        and hf is not None
        and config.parallel_config.tensor_parallel_size == 1
        and config.lora_config is None
        and config.speculative_config is None
        and model.dtype == torch.bfloat16
        and model.quantization == "compressed-tensors"
        and getattr(hf, "model_type", None) == "qwen3_5_text"
        and getattr(hf, "hidden_size", None) == 2048
        and getattr(hf, "intermediate_size", None) == 6144
    )


def activate(worker):
    envs.set_mach_mxfp8_defaults({})
    worker._mach_auto_size = None
    size = model_size(worker.vllm_config)
    if size not in ("0.8b", "2b", "4b") or torch.cuda.get_device_capability(
        worker.device
    ) != (
        12,
        0,
    ):
        return
    defaults = {"VLLM_MACH_MXFP8_SWIGLU_QUANT": True}
    if size == "0.8b":
        if not getattr(worker.vllm_config.model_config, "mach_qwen35_08b", False):
            return
        worker._mach_auto_size = size
        worker._mach_auto_defaults = {
            name: value for name, value in defaults.items() if name not in os.environ
        }
        envs.set_mach_mxfp8_defaults(worker._mach_auto_defaults)
        init_logger(__name__).info(
            "Mach automatic defaults: %s", worker._mach_auto_defaults
        )
        return
    native = False
    if envs.VLLM_MXFP6_SM120_MXFP8_NATIVE:
        try:
            from vllm.model_executor.kernels.linear.mxfp8.mxfp6_sm120 import (
                load_mxfp6_sm120_mxfp8_libraries,
            )

            load_mxfp6_sm120_mxfp8_libraries()
        except (ImportError, OSError, RuntimeError, AttributeError):
            pass
        else:
            native = True
    if native and size == "4b":
        defaults["VLLM_MACH_MXFP8_4B_NATIVE_POLICY"] = "all"
        defaults["VLLM_MXFP6_SM120_PROJECTION_PARALLEL"] = True
        if os.getenv("VLLM_MACH_MXFP8_4B_NATIVE_POLICY", "all") == "all":
            try:
                from .dual import _load_dual_api

                _load_dual_api()
            except (ImportError, OSError, RuntimeError, AttributeError):
                pass
            else:
                defaults["VLLM_MACH_MXFP8_DUAL_POLICY"] = "mach"
        if (
            os.getenv("VLLM_MACH_MXFP8_4B_NATIVE_POLICY", "all") == "all"
            and os.getenv("VLLM_MACH_MXFP8_SWIGLU_QUANT") != "0"
            and not envs.VLLM_MXFP6_SM120_MXFP8_DUAL
        ):
            defaults["VLLM_MACH_MXFP8_NORM_QUANT"] = True
    elif native and size == "2b":
        defaults["VLLM_MACH_MXFP8_2B_NATIVE"] = True
        defaults["VLLM_MACH_MXFP8_2B_BA"] = True
        if _two_b_bf16_gdn_profile(worker.vllm_config):
            defaults["VLLM_MACH_MXFP8_2B_GDN_ORDERED"] = True
            defaults["VLLM_MACH_MXFP8_2B_GDN_MIXED"] = True
    if size == "4b" and importlib.util.find_spec("b12x") is not None:
        defaults["VLLM_MXFP6_SM120_BA_GEMV"] = True
    worker._mach_auto_size = size
    defaults = {
        name: value for name, value in defaults.items() if name not in os.environ
    }
    worker._mach_auto_defaults = defaults
    envs.set_mach_mxfp8_defaults(defaults)
    init_logger(__name__).info("Mach automatic defaults: %s", defaults)


def activate_head(worker):
    """Apply the original automatic NVFP4 head policy for qualified models."""
    if getattr(worker, "_mach_auto_size", None) not in ("2b", "4b"):
        return
    if any(
        (
            envs.VLLM_HYBRID_NVFP4_LM_HEAD,
            envs.VLLM_HYBRID_MXFP4_LM_HEAD,
            envs.VLLM_HYBRID_MXFP8_LM_HEAD,
            envs.VLLM_MACH_MXFP8_HEAD_AUDIT,
        )
    ):
        return
    from vllm.utils.flashinfer import has_flashinfer_b12x_gemm

    runner = worker.model_runner
    model = getattr(runner.model, "language_model", runner.model)
    head = getattr(model, "lm_head", None)
    embedding = getattr(getattr(model, "model", None), "embed_tokens", None)
    weight = getattr(head, "weight", None)
    processor = getattr(model, "logits_processor", None)
    if (
        weight is None
        or embedding is None
        or processor is None
        or runner.batch_sharder is not None
        or tuple(weight.shape) not in ((248320, 2048), (248320, 2560))
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or not weight.is_contiguous()
        or getattr(weight, "_vllm_is_uva_offloaded", False)
        or weight.data_ptr() != embedding.weight.data_ptr()
        or processor.org_vocab_size != 248320
        or processor.head_dtype not in (None, torch.bfloat16)
        or envs.VLLM_HYBRID_NVFP4_LM_HEAD_BACKEND not in ("auto", "b12x")
        or not has_flashinfer_b12x_gemm()
    ):
        return
    values = dict(worker._mach_auto_defaults)
    if weight.shape[1] == 2560:
        if os.getenv("VLLM_MACH_MXFP8_FULL_HEAD") == "0":
            return
        values["VLLM_MACH_MXFP8_FULL_HEAD"] = True
    values["VLLM_MACH_MXFP8_GREEDY_HEAD"] = True
    worker._mach_auto_defaults = {
        name: value for name, value in values.items() if name not in os.environ
    }
    envs.set_mach_mxfp8_defaults(worker._mach_auto_defaults)
    init_logger(__name__).info(
        "Mach auto head uses approximate NVFP4 candidate scoring, not BF16 equivalence"
    )


def activate_graph(worker):
    """Apply the original exact-2048 policy when its graph was captured."""
    if getattr(worker, "_mach_auto_size", None) not in ("2b", "4b"):
        return
    if "VLLM_MACH_MXFP8_GRAPH_POLICY" in os.environ:
        return
    runner = worker.model_runner
    if (
        worker._mach_auto_size == "4b"
        and getattr(runner, "kv_cache_dtype", None) == torch.bfloat16
    ):
        return
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.config import CUDAGraphMode

    cfg = worker.vllm_config
    manager = runner.cudagraph_manager
    if (
        manager is None
        or not manager._graphs_captured
        or manager.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE
    ):
        return
    entries = [
        entry
        for wrapper in list(CUDAGraphWrapper._all_instances)
        if wrapper.vllm_config is cfg
        and wrapper.runtime_mode == CUDAGraphMode.PIECEWISE
        for desc, entry in wrapper.concrete_cudagraph_entries.items()
        if desc.num_tokens == 2048
    ]
    if entries and all(entry.cudagraph is not None for entry in entries):
        worker._mach_auto_defaults["VLLM_MACH_MXFP8_GRAPH_POLICY"] = True
        envs.set_mach_mxfp8_defaults(worker._mach_auto_defaults)
