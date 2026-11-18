# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional small-batch Qwen3.5 BA projection on SM120.

The CuTe GEMV and its private weight storage follow the vLLM Mach adapter.
Preparation happens before memory profiling and graph capture; calls that do
not meet the qualified shape or layout use the original BF16 linear operation.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_SHAPES = {(32, 2048), (64, 2560)}
_M16 = None


def _ba_impl(
    x: torch.Tensor, weight: torch.Tensor, private_weight: torch.Tensor
) -> torch.Tensor:
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.device != weight.device
        or private_weight.device != x.device
        or weight.dtype != torch.bfloat16
        or private_weight.dtype != torch.bfloat16
        or private_weight.shape != weight.shape
        or tuple(weight.shape) not in _SHAPES
    ):
        return torch.nn.functional.linear(x, weight)

    m = int(x.shape[0])
    if (
        m == 16
        and tuple(weight.shape) == (32, 2048)
        and _M16 is not None
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    ):
        return _M16(x, weight)

    if 1 <= m <= 8:
        from .sm120_ba_gemv import get_cached_bf16_gemv_small_n

        if not x.is_contiguous():
            x = x.contiguous()
        if (
            x.data_ptr() % 16 == 0
            and private_weight.is_contiguous()
            and private_weight.data_ptr() % 16 == 0
        ):
            n, k = private_weight.shape
            launch = get_cached_bf16_gemv_small_n(m, n, k)
            if launch is not None:
                y = torch.empty((m, n), dtype=x.dtype, device=x.device)
                launch(x, private_weight, y)
                return y
    return torch.nn.functional.linear(x, weight)


def _ba_fake(
    x: torch.Tensor, weight: torch.Tensor, private_weight: torch.Tensor
) -> torch.Tensor:
    del private_weight
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="sm120_qwen35_ba",
    op_func=_ba_impl,
    mutates_args=[],
    fake_impl=_ba_fake,
)


def _load_optional_m16() -> None:
    global _M16
    try:
        import mxfp6.mxfp8 as mxfp8

        mxfp8.load_library()
        op = torch.ops.mxfp8_sm120.bf16_ba_m16.default
        if str(op._schema) == (
            "mxfp8_sm120::bf16_ba_m16(Tensor x, Tensor weight) -> Tensor"
        ):
            _M16 = op
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass


@torch.inference_mode()
def prepare_model(model: torch.nn.Module, config) -> int:
    """Prepare eligible layers, returning bytes of newly allocated weights."""
    del config

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    layers = []
    for layer in model.modules():
        if not isinstance(layer, QwenGatedDeltaNetAttention):
            continue
        proj = layer.in_proj_ba
        weight = getattr(proj, "weight", None)
        if (
            not isinstance(proj.quant_method, UnquantizedLinearMethod)
            or proj.bias is not None
            or weight is None
            or weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or tuple(weight.shape) not in _SHAPES
            or torch.cuda.get_device_capability(weight.device) != (12, 0)
        ):
            continue
        layers.append(layer)
    if not layers:
        return 0

    try:
        from .sm120_ba_gemv import precompile_bf16_gemv_small_n
    except (ImportError, AttributeError) as exc:
        logger.warning_once("SM120 BA GEMV unavailable; using linear: %s", exc)
        return 0

    _load_optional_m16()
    allocated = 0
    for layer in layers:
        weight = layer.in_proj_ba.weight
        private = layer._sm120_ba_private_weight
        if private is None:
            private = weight.detach().clone().contiguous()
            layer._sm120_ba_private_weight = private
            allocated += private.numel() * private.element_size()
        else:
            # Retain graph-captured storage when a checkpoint is reloaded.
            private.copy_(weight)
        with torch.cuda.device(weight.device):
            precompile_bf16_gemv_small_n(private, log=logger)
            if _M16 is not None and tuple(weight.shape) == (32, 2048):
                x = torch.zeros((16, 2048), device=weight.device, dtype=weight.dtype)
                _M16(x, weight)

    logger.info_once("Prepared SM120 BA GEMV for %d Qwen3.5 layers", len(layers))
    return allocated
