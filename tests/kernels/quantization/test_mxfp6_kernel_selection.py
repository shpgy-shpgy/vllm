# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP6 linear kernel selection logic (CPU-only).

Run `pytest tests/kernels/quantization/test_mxfp6_kernel_selection.py`.
"""

from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.kernels.linear import (
    EmulationMxfp6LinearKernel,
    MxFp6LinearKernel,
    MxFp6LinearLayerConfig,
    init_mxfp6_linear_kernel,
    register_linear_kernel,
)
from vllm.model_executor.kernels.linear.mxfp6.sm120 import Sm120Mxfp6LinearKernel
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.model_executor.layers.quantization.quark.schemes.quark_ocp_mx import (
    supports_sm120_w6a8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E2M3Dynamic,
    kMxfp6E2M3Static,
    kMxfp6E3M2Dynamic,
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
)
from vllm.platforms import PlatformEnum

pytestmark = pytest.mark.cpu_test

# The only implementation available at the moment is software emulation.
_WEIGHT_QUANT_KEYS = [kMxfp6E3M2Static, kMxfp6E2M3Static]


def test_can_implement_is_abstract():
    """Test that can_implement()/is_supported() are properly defined."""
    assert hasattr(MxFp6LinearKernel, "can_implement")
    assert hasattr(MxFp6LinearKernel, "is_supported")


def test_emulation_kernel_rejects_non_mxfp6_weights():
    """EmulationMxfp6LinearKernel must not implement a non-MXFP6 weight
    format."""
    config = MxFp6LinearLayerConfig(weight_quant_key=kMxfp4Static)
    can_implement, reason = EmulationMxfp6LinearKernel.can_implement(config)
    assert not can_implement
    assert reason


@pytest.mark.parametrize("weight_quant_key", _WEIGHT_QUANT_KEYS)
@pytest.mark.parametrize(
    "activation_quant_key",
    [None, kMxfp4Dynamic, kMxfp6E3M2Dynamic, kMxfp6E2M3Dynamic, kMxfp8Dynamic],
)
def test_emulation_kernel_accepts_any_supported_config(
    weight_quant_key, activation_quant_key
):
    """EmulationMxfp6LinearKernel is the only backend today: it must accept
    every supported weight/activation format combination."""
    config = MxFp6LinearLayerConfig(
        weight_quant_key=weight_quant_key, activation_quant_key=activation_quant_key
    )
    can_implement, reason = EmulationMxfp6LinearKernel.can_implement(config)
    assert can_implement, reason


def test_emulation_quantizes_mxfp8_activations_per_group():
    config = MxFp6LinearLayerConfig(
        weight_quant_key=kMxfp6E3M2Static, activation_quant_key=kMxfp8Dynamic
    )
    kernel = EmulationMxfp6LinearKernel(config)
    x = torch.linspace(-9, 7, 3 * 4 * 64, dtype=torch.bfloat16).reshape(3, 4, 64)
    x = x.transpose(0, 1)
    blocks = x.float().reshape(-1, 32)
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(dim=1) / 448)))
    expected = (blocks / scale[:, None]).to(torch.float8_e4m3fn).float()
    expected = (expected * scale[:, None]).to(x.dtype).reshape(x.shape)

    torch.testing.assert_close(kernel.quant_dequant_func(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "weight_key,codes,values",
    [
        (
            kMxfp6E3M2Static,
            [0, 1, 4, 12, 28, 31, 44, 63],
            [0, 0.0625, 0.25, 1, 16, 28, -1, -28],
        ),
        (
            kMxfp6E2M3Static,
            [0, 1, 8, 16, 24, 31, 40, 63],
            [0, 0.125, 1, 2, 4, 7.5, -1, -7.5],
        ),
    ],
)
def test_emulated_w6a8_linear_uses_packed_weights_and_group_scales(
    weight_key, codes, values
):
    codes = torch.tensor(codes * 8, dtype=torch.int32)
    values = torch.tensor(values * 8)
    codes = torch.stack((codes, codes.roll(3)))
    values = torch.stack((values, values.roll(3)))
    c0, c1, c2, c3 = (codes[:, i::4] for i in range(4))
    packed = torch.stack(
        (c0 | (c1 << 6), (c1 >> 2) | (c2 << 4), (c2 >> 4) | (c3 << 2)),
        dim=-1,
    ).to(torch.uint8)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(packed.reshape(2, -1), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(
        torch.tensor([[127, 128], [126, 127]], dtype=torch.uint8),
        requires_grad=False,
    )
    kernel = EmulationMxfp6LinearKernel(
        MxFp6LinearLayerConfig(
            weight_quant_key=weight_key, activation_quant_key=kMxfp8Dynamic
        )
    )
    x = torch.linspace(-1, 1, 64, dtype=torch.bfloat16).reshape(1, 64)
    bias = torch.tensor([1, -2], dtype=x.dtype)
    blocks = x.float().reshape(-1, 32)
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(dim=1) / 448)))
    quantized_x = (blocks / scale[:, None]).to(torch.float8_e4m3fn).float()
    quantized_x = (quantized_x * scale[:, None]).to(x.dtype).reshape(x.shape)
    reference_weights = (
        values.reshape(2, 2, 32) * torch.tensor([[1, 2], [0.5, 1]])[:, :, None]
    )
    expected = torch.nn.functional.linear(
        quantized_x, reference_weights.reshape(2, 64).to(x.dtype), bias
    )
    torch.testing.assert_close(
        kernel.apply_weights(layer, x, bias), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "weight_shape,dtype,weight_key,activation_key,expected",
    [
        ((256, 128), torch.bfloat16, kMxfp6E3M2Static, kMxfp8Dynamic, True),
        ((256, 96), torch.float16, kMxfp6E3M2Static, kMxfp8Dynamic, True),
        ((255, 128), torch.bfloat16, kMxfp6E3M2Static, kMxfp8Dynamic, False),
        ((256, 100), torch.bfloat16, kMxfp6E3M2Static, kMxfp8Dynamic, False),
        (None, torch.bfloat16, kMxfp6E3M2Static, kMxfp8Dynamic, False),
        ((256, 128), torch.float32, kMxfp6E3M2Static, kMxfp8Dynamic, False),
        ((256, 128), torch.bfloat16, kMxfp6E2M3Static, kMxfp8Dynamic, False),
        ((256, 128), torch.bfloat16, kMxfp6E3M2Static, kMxfp4Dynamic, False),
    ],
)
def test_sm120_kernel_accepts_only_supported_w6a8_shapes(
    weight_shape, dtype, weight_key, activation_key, expected
):
    config = MxFp6LinearLayerConfig(
        weight_quant_key=weight_key,
        activation_quant_key=activation_key,
        weight_shape=weight_shape,
        params_dtype=dtype,
        native_sm120_allowed=True,
    )
    assert Sm120Mxfp6LinearKernel.can_implement(config)[0] is expected


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("weight", "dtype", "fp6_e2m3"),
        ("weight", "is_dynamic", True),
        ("weight", "symmetric", False),
        ("weight", "scale_format", "float32"),
        ("activation", "group_size", 64),
        ("activation", "is_dynamic", False),
        ("activation", "symmetric", False),
        ("activation", "scale_format", "float32"),
    ],
)
def test_sm120_requires_the_validated_quark_checkpoint_format(section, field, value):
    weight = {
        "dtype": "fp6_e3m2",
        "qscheme": "per_group",
        "group_size": 32,
        "scale_format": "e8m0",
        "symmetric": True,
        "is_dynamic": False,
    }
    activation = {**weight, "dtype": "fp8_e4m3", "is_dynamic": True}
    assert supports_sm120_w6a8(weight, activation)
    (weight if section == "weight" else activation)[field] = value
    assert not supports_sm120_w6a8(weight, activation)


def test_sm120_requires_a_verified_checkpoint():
    config = MxFp6LinearLayerConfig(
        weight_quant_key=kMxfp6E3M2Static,
        activation_quant_key=kMxfp8Dynamic,
        weight_shape=(256, 128),
        params_dtype=torch.bfloat16,
    )
    assert not Sm120Mxfp6LinearKernel.can_implement(config)[0]


@pytest.mark.parametrize("symmetric", [True, False])
def test_quark_passes_checkpoint_format_to_the_sm120_selector(symmetric):
    weight = {
        "dtype": "fp6_e3m2",
        "qscheme": "per_group",
        "group_size": 32,
        "scale_format": "e8m0",
        "symmetric": symmetric,
        "is_dynamic": False,
    }
    activation = {**weight, "dtype": "fp8_e4m3", "is_dynamic": True}
    config = QuarkConfig(
        {
            "global_quant_config": {"weight": weight, "input_tensors": activation},
            "layer_type_quant_config": {},
            "layer_quant_config": {},
            "exclude": [],
        }
    )
    layer = LinearBase(128, 256, params_dtype=torch.bfloat16, disable_tp=True)
    config.get_quant_method(layer, "test_layer")
    assert layer.scheme.native_sm120_allowed is symmetric


def test_sm120_fake_ops_describe_padded_quantization_and_gemm():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty((5, 256), dtype=torch.bfloat16)
        values, scales = torch.ops.vllm.mxfp6_sm120_quantize_mxfp8_packed(x)
        weight = torch.empty((64, 192), dtype=torch.uint8)
        weight_scale = torch.empty(512, dtype=torch.uint8)
        output = torch.ops.vllm.mxfp6_sm120_gemm(
            values, scales, weight, weight_scale, 64, torch.bfloat16
        )
        fused_values, fused_scales = torch.ops.vllm.mxfp6_sm120_silu_quant(
            torch.empty((5, 512), dtype=torch.bfloat16)
        )
    assert values.shape == (5, 256) and values.dtype == torch.float8_e4m3fn
    assert scales.shape == (128 * 8,) and scales.dtype == torch.uint8
    assert output.shape == (5, 64) and output.dtype == torch.bfloat16
    assert fused_values.shape == values.shape and fused_values.dtype == values.dtype
    assert fused_scales.shape == scales.shape and fused_scales.dtype == scales.dtype


def test_quark_identifies_mxfp6_mxfp8_moe_without_claiming_per_tensor_fp8():
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.quark.quark_moe import (
        QuarkOCP_MX_MoEMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTensorSym,
    )

    weight = {
        "dtype": "fp6_e3m2",
        "qscheme": "per_group",
        "group_size": 32,
        "scale_format": "e8m0",
        "symmetric": True,
        "is_dynamic": False,
    }
    activation = {**weight, "dtype": "fp8_e4m3", "is_dynamic": True}
    config = QuarkConfig(
        {
            "global_quant_config": {"weight": weight, "input_tensors": activation},
            "layer_type_quant_config": {},
            "layer_quant_config": {},
            "exclude": [],
        }
    )
    weight_key, activation_key, method = config.get_quant_method_target(
        "model.layers.0.mlp.experts", RoutedExperts
    )
    assert (weight_key, activation_key, method) == (
        kMxfp6E3M2Static,
        kMxfp8Dynamic,
        QuarkOCP_MX_MoEMethod,
    )
    activation["qscheme"] = "per_tensor"
    weight_key, activation_key, _ = config.get_quant_method_target(
        "model.layers.0.mlp.experts", RoutedExperts
    )
    assert (weight_key, activation_key) == (kMxfp6E3M2Static, kFp8DynamicTensorSym)


def test_sm120_moe_fake_ops_describe_routing_storage():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm.model_executor.layers.fused_moe.experts.mxfp6_sm120_moe import (
        Mxfp6Sm120Experts,
    )

    assert Mxfp6Sm120Experts._supports_quant_scheme(kMxfp6E3M2Static, kMxfp8Dynamic)
    assert not Mxfp6Sm120Experts._supports_quant_scheme(kMxfp6E2M3Static, kMxfp8Dynamic)
    with FakeTensorMode():
        x = torch.empty((5, 256), dtype=torch.bfloat16)
        values, logical_scales = torch.ops.vllm.mxfp6_sm120_quantize_mxfp8(x)
        ids = torch.empty((5, 2), dtype=torch.int32)
        routed = torch.empty((10, 256), dtype=torch.float8_e4m3fn)
        scales, offsets, scale_offsets, inverse = torch.ops.vllm.mxfp6_sm120_route(
            routed, values, logical_scales, ids, None, 8
        )
    assert values.shape == (5, 256)
    assert logical_scales.shape == (5, 8)
    assert scales.shape == ((10 + 8 * 127) * 8,)
    assert offsets.shape == scale_offsets.shape == (9,)
    assert inverse.shape == (10,)


@pytest.mark.parametrize("weight_quant_key", _WEIGHT_QUANT_KEYS)
def test_emulation_kernel_rejects_non_mxfp4_or_mxfp6_activation(weight_quant_key):
    config = MxFp6LinearLayerConfig(
        weight_quant_key=weight_quant_key, activation_quant_key=kMxfp4Static
    )
    can_implement, reason = EmulationMxfp6LinearKernel.can_implement(config)
    assert not can_implement
    assert reason


class OOTMxFp6LinearKernel(MxFp6LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp6LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pass


@patch("vllm.model_executor.kernels.linear.current_platform")
def test_init_mxfp6_linear_kernel_dispatches_to_registered_kernel(platform_mock):
    """init_mxfp6_linear_kernel should select a registered kernel that
    reports itself as supported/able to implement the given config, and
    construct it with that exact config."""
    platform_mock._enum = PlatformEnum.OOT
    register_linear_kernel(OOTMxFp6LinearKernel, PlatformEnum.OOT, "mxfp6")

    kernel = init_mxfp6_linear_kernel(
        weight_quant_key=kMxfp6E3M2Static, activation_quant_key=kMxfp6E3M2Dynamic
    )

    assert isinstance(kernel, OOTMxFp6LinearKernel)
    assert kernel.config == MxFp6LinearLayerConfig(
        weight_quant_key=kMxfp6E3M2Static, activation_quant_key=kMxfp6E3M2Dynamic
    )


class UnsupportedMxFp6LinearKernel(MxFp6LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return False, "never supported"

    @classmethod
    def can_implement(cls, config: MxFp6LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pass


@patch("vllm.model_executor.kernels.linear.current_platform")
def test_init_mxfp6_linear_kernel_raises_when_no_kernel_matches(platform_mock):
    platform_mock._enum = PlatformEnum.UNSPECIFIED
    register_linear_kernel(
        UnsupportedMxFp6LinearKernel, PlatformEnum.UNSPECIFIED, "mxfp6"
    )

    with pytest.raises(ValueError, match="Failed to find a kernel"):
        init_mxfp6_linear_kernel(weight_quant_key=kMxfp6E3M2Static)
