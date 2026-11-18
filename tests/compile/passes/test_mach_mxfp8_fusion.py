# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the SM120 MXFP8 pattern rewrites on the active compiler."""

import pytest
import torch

import vllm.ir.ops
from tests.compile.backend import TestBackend
from vllm.compilation.passes.fusion.act_quant_fusion import ActivationQuantFusionPass
from vllm.compilation.passes.fusion.rms_quant_fusion import RMSNormQuantFusionPass
from vllm.compilation.passes.utility.noop_elimination import NoOpEliminationPass
from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    PassConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    fused_add_rms_norm_mxfp8_quant,
    mxfp8_e4m3_quantize,
    silu_and_mul_mxfp8_quant,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="requires SM120",
)


def _valid_scales(scales, rows, width):
    row = torch.arange(rows, device=scales.device)[:, None]
    group = torch.arange(width // 32, device=scales.device)[None, :]
    offsets = (
        ((row // 128 * ((width // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
        + row % 128 // 32
    ) * 4 + group % 4
    return scales.flatten()[offsets]


def _config():
    return VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["+silu_and_mul"],
            pass_config=PassConfig(fuse_act_quant=True, fuse_norm_quant=True),
        )
    )


def test_silu_mxfp8_pattern_rewrites_to_fused_kernel():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.silu = SiluAndMul()

        def forward(self, x):
            return mxfp8_e4m3_quantize(self.silu(x), is_sf_swizzled_layout=True)

    config = _config()
    with (
        set_current_vllm_config(config),
        config.kernel_config.ir_op_priority.set_priority(),
    ):
        fusion = ActivationQuantFusionPass(config)
        backend = TestBackend(
            NoOpEliminationPass(config), fusion, PostCleanupPass(config)
        )
        x = torch.randn((5, 256), dtype=torch.bfloat16, device="cuda")
        actual, actual_scales = torch.compile(Model(), backend=backend)(x)
        expected, expected_scales = silu_and_mul_mxfp8_quant(x)
        assert fusion.matched_count == 1
        backend.check_after_ops([torch.ops.vllm.silu_and_mul_mxfp8_quant.default])
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(
            _valid_scales(actual_scales, 5, 128), _valid_scales(expected_scales, 5, 128)
        )


def test_add_rms_mxfp8_pattern_rewrites_to_fused_kernel():
    class Model(torch.nn.Module):
        def forward(self, x, residual, weight):
            output, residual = vllm.ir.ops.fused_add_rms_norm(x, residual, weight, 1e-5)
            quantized, scales = mxfp8_e4m3_quantize(output, is_sf_swizzled_layout=True)
            return quantized, residual, scales

    config = _config()
    with (
        set_current_vllm_config(config),
        config.kernel_config.ir_op_priority.set_priority(),
    ):
        fusion = RMSNormQuantFusionPass(config)
        backend = TestBackend(
            NoOpEliminationPass(config), fusion, PostCleanupPass(config)
        )
        x = torch.randn((5, 128), dtype=torch.bfloat16, device="cuda")
        residual = torch.randn_like(x)
        weight = torch.randn((128,), dtype=torch.bfloat16, device="cuda")
        actual, actual_residual, actual_scales = torch.compile(
            Model(), backend=backend
        )(x, residual, weight)
        expected, expected_scales, expected_residual = fused_add_rms_norm_mxfp8_quant(
            x, residual, weight, 1e-5
        )
        assert fusion.matched_count == 1
        backend.check_after_ops([torch.ops.vllm.fused_add_rms_norm_mxfp8_quant.default])
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(actual_residual, expected_residual)
        assert torch.equal(
            _valid_scales(actual_scales, 5, 128), _valid_scales(expected_scales, 5, 128)
        )
