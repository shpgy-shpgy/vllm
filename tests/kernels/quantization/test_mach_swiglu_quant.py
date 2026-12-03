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


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120 MXFP8",
)
@pytest.mark.parametrize("rows", [1, 16, 129, 4096])
@torch.inference_mode()
def test_down_projection_mach_sm120_native_matches_gemm_from_float(rows):
    """Mxfp8Sm120LinearKernel fused SwiGLU matches unfused gemm_from_float."""
    dense_mxfp8 = pytest.importorskip("vllm_mach.mxfp6.dense_mxfp8")
    mxfp8_rt = pytest.importorskip("mxfp6.mxfp8")
    from flashinfer import mxfp8_quantize

    from vllm.mach.mxfp6.swiglu_quant import _down_impl, _is_mach_sm120_mxfp8_kernel
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig

    mxfp8_rt.load_library()
    kernel = dense_mxfp8.Mxfp8Sm120LinearKernel(
        Mxfp8LinearLayerConfig(weight_shape=(1024, 3584))
    )
    assert _is_mach_sm120_mxfp8_kernel(kernel)

    torch.manual_seed(7)
    width = 7168
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    w_fp8, w_sf_raw = mxfp8_quantize(
        torch.randn((1024, width // 2), dtype=torch.bfloat16, device="cuda"),
        is_sf_swizzled_layout=False,
    )
    w_sf = mxfp8_rt.pack_scales(w_sf_raw.view(1024, width // 64).contiguous())
    producer = torch.compile(_producer, fullgraph=True)
    actual = _down_impl(x, w_fp8, w_sf, "mach-sm120-native", False)
    expected = torch.ops.mxfp8_sm120.gemm_from_float(producer(x), w_fp8, w_sf)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120 MXFP8",
)
@pytest.mark.parametrize("rows", [4, 132])
@torch.inference_mode()
def test_vision_fused_residual_layernorm_and_qkv_rope(rows):
    """Fused residual+bias+LN+quant, merge+quant, and QKV bias+RoPE match reference."""
    from flashinfer import mxfp8_quantize

    from vllm.mach.mxfp6.qwen35_08b_kernels import (
        qkv_bias_rope_,
        residual_bias_layer_norm_merge_quant,
        residual_bias_layer_norm_quant,
    )
    from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb_qkv_

    torch.manual_seed(11)
    width, num_heads, head_dim = 768, 12, 64
    res = torch.randn((rows, 1, width), device="cuda", dtype=torch.bfloat16)
    x = torch.randn((rows, 1, width), device="cuda", dtype=torch.bfloat16)
    pb = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
    ln = torch.nn.LayerNorm(width, eps=1e-6, device="cuda", dtype=torch.bfloat16)
    torch.nn.init.normal_(ln.weight, 1.0, 0.2)
    torch.nn.init.normal_(ln.bias, 0.0, 0.2)

    def _used_sf_offsets(m: int, k: int) -> torch.Tensor:
        row = torch.arange(m, device="cuda")[:, None]
        group = torch.arange(k // 32, device="cuda")[None, :]
        return (
            ((row // 128 * ((k // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
            + row % 128 // 32
        ) * 4 + group % 4

    offsets = _used_sf_offsets(rows, width)
    for bias in (None, pb):
        ref_res = res + (x + bias if bias is not None else x)
        ref_ln = ln(ref_res)
        _, ref_sf = mxfp8_quantize(
            ref_ln.reshape(-1, width).contiguous(), is_sf_swizzled_layout=True
        )
        got_res = res.clone()
        got_q, got_sf, got_shape = residual_bias_layer_norm_quant(
            got_res, x, bias, ln.weight, ln.bias, ln.eps
        )
        assert got_shape == (rows, 1, width)
        assert got_q.shape == (rows, width)
        assert torch.equal(got_res, ref_res)
        assert torch.equal(got_sf.flatten()[offsets], ref_sf.flatten()[offsets])

    ref_merged = ln(res + (x + pb)).view(-1, width * 4).contiguous()
    _, ref_msf = mxfp8_quantize(ref_merged, is_sf_swizzled_layout=True)
    got_mq, got_msf, got_mshape = residual_bias_layer_norm_merge_quant(
        res, x, pb, ln.weight, ln.bias, ln.eps
    )
    moffsets = _used_sf_offsets(rows // 4, width * 4)
    assert got_mshape == (rows // 4, width * 4)
    assert got_mq.shape == (rows // 4, width * 4)
    assert torch.equal(got_msf.flatten()[moffsets], ref_msf.flatten()[moffsets])

    qkv = torch.randn((rows, 3 * width), device="cuda", dtype=torch.bfloat16)
    qkv_bias = torch.randn((3 * width,), device="cuda", dtype=torch.bfloat16)
    angles = torch.randn((rows, head_dim // 2), device="cuda", dtype=torch.float32)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)

    ref_qkv = (qkv + qkv_bias).view(1, rows, 3, num_heads, head_dim)
    apply_rotary_emb_qkv_(ref_qkv, cos, sin, interleaved=False)
    got_qkv = qkv.clone()
    qkv_bias_rope_(got_qkv, qkv_bias, cos, sin, num_heads, head_dim)
    assert torch.equal(got_qkv, ref_qkv.view(rows, 3 * width))
