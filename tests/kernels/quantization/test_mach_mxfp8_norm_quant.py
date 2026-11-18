# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="SM120 required",
)


@pytest.mark.parametrize("k", [2048, 2560])
@pytest.mark.parametrize("rows", [1, 4, 16, 32, 64])
@torch.inference_mode()
def test_fused_norm_preserves_fp32_residual_sum_on_graph_replay(k, rows):
    """Catch premature BF16 rounding before norm; compare valid scale bytes."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        fused_add_rms_norm_mxfp8_quant,
        mxfp8_e4m3_quantize,
    )

    torch.manual_seed(20261013)
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    gamma = 1 + torch.randn(k, device="cuda", dtype=torch.bfloat16).float()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_add_rms_norm_mxfp8_quant(x, residual, gamma, 1e-6)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        values, scales, output_residual = fused_add_rms_norm_mxfp8_quant(
            x, residual, gamma, 1e-6
        )
    row = torch.arange(rows, device="cuda")[:, None]
    group = torch.arange(k // 32, device="cuda")[None, :]
    offsets = (
        ((row // 128 * ((k // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
        + row % 128 // 32
    ) * 4 + group % 4
    for exponent in (-10, 0, 10):
        x.normal_().mul_(2.0**exponent)
        residual.normal_().mul_(2.0**exponent)
        graph.replay()
        summed = x.float() + residual.float()
        normalized = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)
        reference, reference_scales = mxfp8_e4m3_quantize(
            (normalized * gamma).to(x.dtype), is_sf_swizzled_layout=True
        )
        assert torch.equal(output_residual, summed.to(x.dtype))
        assert torch.equal(values.view(torch.uint8), reference.view(torch.uint8))
        assert torch.equal(
            scales.flatten()[offsets], reference_scales.flatten()[offsets]
        )
