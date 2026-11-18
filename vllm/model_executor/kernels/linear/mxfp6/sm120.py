# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional SM120 W6A8 backend for MXFP6 E3M2 linear layers."""

import importlib

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import MxFp6LinearKernel, MxFp6LinearLayerConfig


def _quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        envs.VLLM_MXFP8_FUSED_PADDING
        and x.dtype == torch.bfloat16
        and 0 < x.shape[0] <= 320
        and current_platform.is_device_capability(120)
    ):
        from vllm.model_executor.layers.quantization.utils.mxfp8_fused_padding import (
            quantize_mxfp8_with_padding,
        )

        return quantize_mxfp8_with_padding(x)
    mxfp6 = importlib.import_module("mxfp6")
    operand = mxfp6.quantize_mxfp8(x)
    return operand.values.view(torch.float8_e4m3fn), operand.scales


def _quantize_mxfp8_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    padded_rows = (x.shape[0] + 127) // 128 * 128
    scales = torch.empty(
        padded_rows * (x.shape[1] // 32), dtype=torch.uint8, device=x.device
    )
    return values, scales


direct_register_custom_op(
    op_name="mxfp6_sm120_quantize_mxfp8_packed",
    op_func=_quantize_mxfp8,
    mutates_args=[],
    fake_impl=_quantize_mxfp8_fake,
)


def _silu_quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.quantization.utils.mxfp8_fused_padding import (
        silu_mul_quantize_mxfp8_with_padding,
    )

    return silu_mul_quantize_mxfp8_with_padding(x)


def _silu_quantize_mxfp8_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _quantize_mxfp8_fake(x[:, : x.shape[1] // 2])


direct_register_custom_op(
    op_name="mxfp6_sm120_silu_quant",
    op_func=_silu_quantize_mxfp8,
    mutates_args=[],
    fake_impl=_silu_quantize_mxfp8_fake,
)


def _gemm_w6a8(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_features: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    importlib.import_module("mxfp6").load_library()
    return torch.ops.mxfp6.gemm_w6a8(
        x.view(torch.uint8),
        weight,
        x_scale,
        weight_scale,
        x.shape[0],
        output_features,
        x.shape[1],
        1.0,
        output_dtype,
    )


def _gemm_w6a8_fake(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_features: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], output_features), device=x.device, dtype=output_dtype
    )


direct_register_custom_op(
    op_name="mxfp6_sm120_gemm",
    op_func=_gemm_w6a8,
    mutates_args=[],
    fake_impl=_gemm_w6a8_fake,
)


class Sm120Mxfp6LinearKernel(MxFp6LinearKernel):
    """Run E3M2 weights and dynamic E4M3 activations using mxfp6-sm120."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda() or not current_platform.is_device_capability(
            120
        ):
            return False, "requires an SM120 CUDA device"
        try:
            mxfp6 = importlib.import_module("mxfp6")
            required = (
                "load_library",
                "pack_scales",
                "quantize_mxfp8",
                "gemm_w6a8",
                "PackedMXFP6Tensor",
                "autotune_w6a8",
                "begin_workspace_planning",
                "finalize_workspace_planning",
                "workspace_stats",
            )
            if not all(hasattr(mxfp6, name) for name in required):
                return False, "mxfp6-sm120 does not provide the required API"
            mxfp6.load_library()
        except Exception as exc:
            return False, f"mxfp6-sm120 could not be loaded: {exc}"
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp6LinearLayerConfig) -> tuple[bool, str | None]:
        if not config.native_sm120_allowed:
            return False, "checkpoint format was not validated for SM120 W6A8"
        if (
            config.weight_quant_key != kMxfp6E3M2Static
            or config.activation_quant_key != kMxfp8Dynamic
        ):
            return False, "requires MXFP6 E3M2 weights and dynamic MXFP8 activations"
        if config.params_dtype not in (torch.float16, torch.bfloat16):
            return False, "requires FP16 or BF16 activations"
        if config.weight_shape is None:
            return False, "requires the logical weight shape"
        n, k = config.weight_shape
        if n <= 0 or k <= 0 or n % 8 or k % 32:
            return False, "requires N divisible by 8 and K divisible by 32"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert self.config.weight_shape is not None
        n, k = self.config.weight_shape
        padded_k = (k + 127) // 128 * 128
        weight = layer.weight.data.contiguous()
        scale = layer.weight_scale.data.contiguous()
        if padded_k != k:
            weight = F.pad(weight, (0, (padded_k - k) * 3 // 4))
            scale = F.pad(scale, (0, (padded_k - k) // 32), value=127)
        mxfp6 = importlib.import_module("mxfp6")
        replace_parameter(layer, "weight", weight)
        replace_parameter(layer, "weight_scale", mxfp6.pack_scales(scale))
        self.output_features = n
        self.input_features = k
        self.padded_input_features = padded_k

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_shape = (*x.shape[:-1], self.output_features)
        if x.numel() == 0:
            return x.new_empty(output_shape)
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        if self.padded_input_features != self.input_features:
            x_2d = F.pad(x_2d, (0, self.padded_input_features - self.input_features))
        values, scales = torch.ops.vllm.mxfp6_sm120_quantize_mxfp8_packed(x_2d)
        output = torch.ops.vllm.mxfp6_sm120_gemm(
            values,
            scales,
            layer.weight,
            layer.weight_scale,
            self.output_features,
            x.dtype,
        ).reshape(output_shape)
        return output if bias is None else output + bias


def _native_problems(model: torch.nn.Module):
    problems = {}
    for layer in model.modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "ocp_mx_linear", None)
        if not isinstance(kernel, Sm120Mxfp6LinearKernel):
            continue
        weight, scales = layer.weight, layer.weight_scale
        key = (
            weight.device,
            kernel.output_features,
            kernel.padded_input_features,
            kernel.config.params_dtype,
        )
        problems.setdefault(key, (kernel, weight, scales))
    return list(problems.values())


def _warmup_problems(problems, sizes: list[int], *, autotune: bool) -> None:
    mxfp6 = importlib.import_module("mxfp6")
    for kernel, weight, scales in problems:
        packed = mxfp6.PackedMXFP6Tensor(
            values=weight,
            scales=scales,
            rows=kernel.output_features,
            k=kernel.padded_input_features,
        )
        for size in sizes:
            x = torch.empty(
                (size, kernel.padded_input_features),
                device=weight.device,
                dtype=kernel.config.params_dtype,
            ).uniform_(-1, 1)
            quantized = mxfp6.quantize_mxfp8(x)
            if autotune:
                mxfp6.autotune_w6a8(
                    quantized, packed, out_dtype=kernel.config.params_dtype
                )
            mxfp6.gemm_w6a8(quantized, packed, out_dtype=kernel.config.params_dtype)


@torch.inference_mode()
def warmup_sm120(model: torch.nn.Module, token_sizes: list[int]) -> None:
    """Plan workspaces and tune native shapes before CUDA graph capture."""
    problems = _native_problems(model)
    sizes = sorted({size for size in token_sizes if size > 0}, reverse=True)
    if not problems or not sizes:
        return
    mxfp6 = importlib.import_module("mxfp6")
    device = problems[0][1].device
    mxfp6.begin_workspace_planning(device)
    _warmup_problems(problems, sizes, autotune=True)
    mxfp6.finalize_workspace_planning(device)
    torch.accelerator.synchronize()


@torch.inference_mode()
def warmup_sm120_stream(model: torch.nn.Module, token_sizes: list[int]) -> None:
    """Register a CUDA graph capture stream with the frozen workspace pool."""
    problems = _native_problems(model)
    sizes = sorted({size for size in token_sizes if size > 0})
    if not problems or not sizes:
        return
    mxfp6 = importlib.import_module("mxfp6")
    device = problems[0][1].device
    stats = mxfp6.workspace_stats(device)
    if not stats["layouts"]:
        return
    old_lanes = stats["lanes"]
    for problem in problems:
        for size in sizes:
            _warmup_problems([problem], [size], autotune=False)
            if mxfp6.workspace_stats(device)["lanes"] > old_lanes:
                torch.accelerator.synchronize()
                return
