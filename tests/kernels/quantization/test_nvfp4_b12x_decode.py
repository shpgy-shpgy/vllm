# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    flashinfer_scaled_fp4_mm,
    has_flashinfer_b12x_gemm,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(120)
    or not has_flashinfer_b12x_gemm(),
    reason="FlashInfer b12x requires SM120",
)


@pytest.mark.parametrize(
    "m,n,packed_k,dtype,expected",
    [
        (1, 2048, 1024, torch.bfloat16, "b12x"),
        (64, 2048, 1024, torch.bfloat16, "b12x"),
        (65, 2048, 1024, torch.bfloat16, "cutlass"),
        (15, 2048, 3072, torch.bfloat16, "cutlass"),
        (16, 2048, 3072, torch.bfloat16, "b12x"),
        (64, 12288, 1024, torch.bfloat16, "b12x"),
        (63, 12288, 1024, torch.bfloat16, "cutlass"),
        (64, 5120, 1024, torch.bfloat16, "b12x"),
        (64, 5120, 1024, torch.float16, "cutlass"),
    ],
)
def test_decode_backend_matches_source_shapes(
    monkeypatch, m, n, packed_k, dtype, expected
):
    import flashinfer

    calls = []

    def fake_mm(a, b, a_scale, b_scale, alpha, out_dtype, **kwargs):
        calls.append((kwargs["backend"], a_scale.dtype, b_scale.dtype))
        return torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)

    monkeypatch.setattr(flashinfer, "mm_fp4", fake_mm)
    a = torch.empty((m, packed_k), dtype=torch.uint8, device="cuda")
    b = torch.empty((n, packed_k), dtype=torch.uint8, device="cuda")
    scale = torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    out = flashinfer_scaled_fp4_mm(a, b, scale, scale, alpha, dtype, "b12x-decode")
    assert out.shape == (m, n)
    assert calls == [(expected, torch.uint8, torch.uint8)]


@pytest.mark.parametrize("m,expected_backend", [(4, "b12x"), (65, "cutlass")])
@torch.inference_mode()
def test_decode_backend_matches_direct_gemm_and_graph(m, expected_backend):
    torch.manual_seed(42)
    a = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda")
    a_scale = 2688 / a.abs().amax().float()
    b_scale = 2688 / b.abs().amax().float()
    alpha = 1 / (a_scale * b_scale)
    a_fp4, a_sf = ops.scaled_fp4_quant(a, a_scale, backend="flashinfer-cutlass")
    b_fp4, b_sf = ops.scaled_fp4_quant(b, b_scale, backend="flashinfer-cutlass")
    args = (a_fp4, b_fp4, a_sf, b_sf, alpha, torch.bfloat16)
    direct = flashinfer_scaled_fp4_mm(*args, expected_backend)
    actual = flashinfer_scaled_fp4_mm(*args, "b12x-decode")
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flashinfer_scaled_fp4_mm(*args, "b12x-decode")
    graph.replay()
    torch.testing.assert_close(captured, direct, rtol=0, atol=0)
