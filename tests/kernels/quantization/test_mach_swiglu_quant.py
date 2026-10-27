# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the upstream producer contract, not just dequantized tolerances."""

import pytest
import torch

from vllm.mach.mxfp6.swiglu_quant import quantize
from vllm.platforms import current_platform


def test_rejects_unsupported_layout():
    with pytest.raises(ValueError):
        quantize(torch.empty((4, 18432), dtype=torch.bfloat16))


def _producer(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120 E8M0 instructions",
)
@pytest.mark.parametrize(
    "rows,width",
    [
        (rows, width)
        for width in (7168, 12288, 18432)
        for rows in (1, 4, 16, 24, 32, 64, 128)
    ]
    + [(rows, 7168) for rows in (129, 512, 1024, 2048, 4096, 6144, 8192, 16384)],
)
@torch.inference_mode()
def test_compiled_producer_bytes_and_graph_replay(rows, width):
    """Match compiled SiLU/mul + FlashInfer, including changing graph inputs."""
    from flashinfer import mxfp8_quantize

    torch.manual_seed(812)
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    producer = torch.compile(_producer, fullgraph=True)
    producer(x)
    quantize(x)
    k = width // 2
    row = torch.arange(rows, device="cuda")[:, None]
    group = torch.arange(k // 32, device="cuda")[None, :]
    offsets = (
        ((row // 128 * ((k // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
        + row % 128 // 32
    ) * 4 + group % 4
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quantize(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        values, scales = quantize(x)
        consumed = values.float().sum(dim=1)
    for magnitude in (0.0, 0.01, 1.0, 10.0):
        x.normal_().mul_(magnitude)
        x[:, :32] = 0
        graph.replay()
        expected, sf = mxfp8_quantize(producer(x), is_sf_swizzled_layout=True)
        assert torch.equal(values.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales.flatten()[offsets], sf.flatten()[offsets])
        torch.testing.assert_close(
            consumed, expected.float().sum(dim=1), rtol=0, atol=0
        )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120",
)
@pytest.mark.parametrize(
    "rows,width,native",
    [
        (rows, width, native)
        for width in (12288, 18432)
        for rows in (1, 16, 64, 129)
        for native in (False, True, "2b", "4b")
    ]
    + [(rows, 7168, False) for rows in (1, 16, 64, 129, 512, 4096, 8192, 16384, 16385)],
)
@torch.inference_mode()
def test_down_projection_and_large_m_fallback(rows, width, native):
    from flashinfer import mxfp8_quantize

    from vllm.mach.mxfp6.swiglu_quant import _down_impl
    from vllm.utils.flashinfer import mm_mxfp8

    if native:
        from vllm.model_executor.kernels.linear.mxfp8.mxfp6_sm120 import (
            load_mxfp6_sm120_mxfp8_libraries,
        )

        load_mxfp6_sm120_mxfp8_libraries()
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    weight, ws = mxfp8_quantize(
        torch.randn((128, width // 2), dtype=torch.bfloat16, device="cuda"),
        is_sf_swizzled_layout=True,
    )
    producer = torch.compile(_producer, fullgraph=True)
    producer(x)
    backend = f"mach-{native}-native" if native in ("2b", "4b") else "cutlass"
    use_native = native is True
    _down_impl(x, weight, ws, backend, use_native)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _down_impl(x, weight, ws, backend, use_native)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = _down_impl(x, weight, ws, backend, use_native)
    for _ in range(3):
        x.normal_()
        graph.replay()
        values, sf = mxfp8_quantize(producer(x), is_sf_swizzled_layout=True)
        if native in ("2b", "4b"):
            expected = torch.ops.vllm.mxfp6_sm120_native_mxfp8_gemm(
                values,
                weight,
                sf,
                ws,
            )
        elif native and rows <= 64:
            expected = torch.ops.vllm.mxfp6_sm120_native_mxfp8_gemm_pdl(
                values,
                weight,
                sf,
                ws,
            )
        else:
            expected = mm_mxfp8(
                values, weight.t(), sf, ws, out_dtype=torch.bfloat16, backend="cutlass"
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120 MXFP8",
)
@pytest.mark.parametrize("rows", [1, 129])
@pytest.mark.parametrize("tanh", [False, True])
@torch.inference_mode()
def test_vision_bias_gelu_quant_preserves_bf16_boundaries(rows, tanh):
    """Graph replay matches BF16 bias + GELU + FlashInfer bytes and used scales."""
    from flashinfer import mxfp8_quantize
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )

    from vllm.mach.mxfp6.qwen35_08b_kernels import bias_gelu_quant, normalize_pixels
    from vllm.transformers_utils.processors.qwen3_5 import normalization_lut

    torch.manual_seed(42)
    width = 3072
    x = torch.randn(rows, 1, width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    pixels = torch.randint(0, 256, (rows, 1536), device="cuda", dtype=torch.uint8)
    lut = normalization_lut(Qwen2VLImageProcessor()).cuda()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        bias_gelu_quant(x, bias, tanh=tanh)
        normalize_pixels(pixels, lut)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        values, scales, _ = bias_gelu_quant(x, bias, tanh=tanh)
        normalized = normalize_pixels(pixels, lut)
    row = torch.arange(rows, device="cuda")[:, None]
    group = torch.arange(width // 32, device="cuda")[None, :]
    offsets = (
        ((row // 128 * ((width // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
        + row % 128 // 32
    ) * 4 + group % 4
    for magnitude in (0.0, 0.01, 1.0, 10.0):
        x.normal_().mul_(magnitude)
        pixels.random_(0, 256)
        graph.replay()
        y = torch.nn.functional.gelu(x + bias, approximate="tanh" if tanh else "none")
        expected, sf = mxfp8_quantize(
            y.reshape(rows, width), is_sf_swizzled_layout=True
        )
        assert torch.equal(values.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales.flatten()[offsets], sf.flatten()[offsets])
        channels = torch.arange(pixels.shape[1], device="cuda") // (
            pixels.shape[1] // 3
        )
        assert torch.equal(normalized, lut[channels[None, :], pixels.long()])
