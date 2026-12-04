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


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120 MXFP8",
)
@pytest.mark.parametrize("rows", [1, 16, 133])
@torch.inference_mode()
def test_llm_fused_norm_gate_quant_kernels(rows):
    """GDN gated RMSNorm, Add+GemmaRMSNorm, and sigmoid-gate quant match reference."""
    from flashinfer import mxfp8_quantize

    from vllm.mach.mxfp6.qwen35_08b_kernels import (
        add_gemma_rmsnorm_quant,
        gdn_gated_rms_norm_quant,
        sigmoid_gate_quant,
    )

    def _used_sf_offsets(m: int, k: int) -> torch.Tensor:
        row = torch.arange(m, device="cuda")[:, None]
        group = torch.arange(k // 32, device="cuda")[None, :]
        return (
            ((row // 128 * ((k // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
            + row % 128 // 32
        ) * 4 + group % 4

    torch.manual_seed(17)
    eps = 1e-6

    # 1. GDN gated RMSNorm + MXFP8 quant (strided z from packed in_proj_qkvz)
    h, d = 16, 128
    core = torch.randn((rows, h, d), device="cuda", dtype=torch.bfloat16)
    qkvz = torch.randn((rows, 8192), device="cuda", dtype=torch.bfloat16)
    z = qkvz[:, 6144:].view(rows, h, d)
    nw = torch.randn((d,), device="cuda", dtype=torch.float32)
    cf = core.float()
    ref_gdn = (
        (
            cf
            * torch.rsqrt(cf.square().mean(-1, keepdim=True) + eps)
            * nw
            * torch.nn.functional.silu(z.float())
        )
        .to(torch.bfloat16)
        .reshape(rows, h * d)
    )
    ref_q, ref_sf = mxfp8_quantize(ref_gdn, is_sf_swizzled_layout=True)
    got_q, got_sf = gdn_gated_rms_norm_quant(core, z, nw, eps)
    offs = _used_sf_offsets(rows, h * d)
    assert torch.equal(got_sf.flatten()[offs], ref_sf.flatten()[offs])
    torch.testing.assert_close(got_q.float(), ref_q.float(), rtol=0.15, atol=1e-2)

    # 2. Add + GemmaRMSNorm + MXFP8 quant
    k = 1024
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
    res = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
    gamma = torch.randn((k,), device="cuda", dtype=torch.float32) + 1.0
    h_sum = x.float() + res.float()
    ref_norm = (
        h_sum * torch.rsqrt(h_sum.square().mean(-1, keepdim=True) + eps) * gamma
    ).to(torch.bfloat16)
    ref_nq, ref_nsf = mxfp8_quantize(ref_norm, is_sf_swizzled_layout=True)
    got_nq, got_nsf, got_res = add_gemma_rmsnorm_quant(x, res, gamma, eps)
    offs_k = _used_sf_offsets(rows, k)
    assert torch.equal(got_res, h_sum.to(torch.bfloat16))
    assert torch.equal(got_nsf.flatten()[offs_k], ref_nsf.flatten()[offs_k])
    torch.testing.assert_close(got_nq.float(), ref_nq.float(), rtol=0.15, atol=1e-2)

    # 3. FullAttn sigmoid gate + MXFP8 quant
    attn_out = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
    gate_buf = torch.randn((rows, 4096), device="cuda", dtype=torch.bfloat16)
    gate = gate_buf[:, 2048:]
    ref_sg = (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    ref_sq, ref_ssf = mxfp8_quantize(ref_sg, is_sf_swizzled_layout=True)
    got_sq, got_ssf = sigmoid_gate_quant(attn_out, gate)
    offs_g = _used_sf_offsets(rows, 2048)
    assert torch.equal(got_ssf.flatten()[offs_g], ref_ssf.flatten()[offs_g])
    assert torch.equal(got_sq.view(torch.uint8), ref_sq.view(torch.uint8))


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Requires CUDA",
)
@pytest.mark.parametrize("num_decodes", [0, 3])
@torch.inference_mode()
def test_fused_causal_conv1d_post_conv_prep(num_decodes):
    """Fused conv1d+SiLU+split+L2norm+gating matches unfused path and conv_state."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn,
        causal_conv1d_update,
    )
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (  # noqa: E501
        fused_causal_conv1d_post_conv_prep,
        fused_post_conv_prep,
    )
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

    torch.manual_seed(23)
    device = torch.device("cuda")
    seqlens = [1] * num_decodes + [1, 2, 3, 7, 19, 65]
    total_len = sum(seqlens)
    batch = len(seqlens)
    h, hv, k, v = 16, 16, 128, 128
    dim = 2 * h * k + hv * v

    x = torch.randn((total_len, dim), dtype=torch.bfloat16, device=device)
    w = torch.randn((dim, 4), dtype=torch.bfloat16, device=device) * 0.2
    a = torch.randn((total_len, hv), dtype=torch.bfloat16, device=device)
    b = torch.randn((total_len, hv), dtype=torch.bfloat16, device=device)
    a_log = torch.randn((hv,), dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn((hv,), dtype=torch.float32, device=device) * 0.5
    cs_init = torch.randn((32, dim, 3), dtype=torch.bfloat16, device=device)
    cache_indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    has_initial = torch.tensor(
        [True if i < num_decodes else (i % 2 == 0) for i in range(batch)],
        dtype=torch.bool,
        device=device,
    )
    qsl_cpu = torch.tensor(
        [0] + torch.cumsum(torch.tensor(seqlens), 0).tolist(), dtype=torch.int32
    )
    qsl_dev = qsl_cpu.to(device)
    nums_dict, bptr, optr = compute_causal_conv1d_metadata(qsl_cpu, device=device)

    meta = SimpleNamespace(
        nums_dict=nums_dict,
        batch_ptr=bptr,
        token_chunk_offset_ptr=optr,
    )

    cs_ref = cs_init.clone()
    conv_ref = causal_conv1d_fn(
        x.transpose(0, 1),
        w,
        None,
        activation="silu",
        conv_states=cs_ref,
        has_initial_state=has_initial,
        cache_indices=cache_indices,
        query_start_loc=qsl_dev,
        metadata=meta,
    ).transpose(0, 1)
    q_ref, k_ref, v_ref, g_ref, beta_ref = fused_post_conv_prep(
        conv_ref[num_decodes:],
        a[num_decodes:],
        b[num_decodes:],
        a_log,
        dt_bias,
        h,
        k,
        v,
        apply_l2norm=True,
        output_g_exp=True,
    )

    cs_got = cs_init.clone()
    if num_decodes > 0:
        decode_got = causal_conv1d_update(
            x[:num_decodes],
            cs_got,
            w,
            None,
            "silu",
            conv_state_indices=cache_indices[:num_decodes],
            validate_data=True,
            out=torch.empty_like(x[:num_decodes]),
        )
        torch.testing.assert_close(
            decode_got, conv_ref[:num_decodes], rtol=1e-2, atol=2e-2
        )

    q_got, k_got, v_got, g_got, beta_got = fused_causal_conv1d_post_conv_prep(
        x=x,
        weight=w,
        bias=None,
        conv_states=cs_got,
        cache_indices=cache_indices,
        has_initial_state=has_initial,
        query_start_loc=qsl_dev,
        batch_ptr=nums_dict[8]["batch_ptr"][num_decodes:],
        token_chunk_offset_ptr=nums_dict[8]["token_chunk_offset_ptr"][num_decodes:],
        num_chunks=int(nums_dict[8]["tot"]) - num_decodes,
        a=a,
        b=b,
        A_log=a_log,
        dt_bias=dt_bias,
        num_k_heads=h,
        head_k_dim=k,
        head_v_dim=v,
        activation="silu",
        apply_l2norm=True,
        output_g_exp=True,
        out_tok_offset=num_decodes,
        block_m=8,
    )
    assert torch.equal(cs_got, cs_ref)
    torch.testing.assert_close(g_got, g_ref, rtol=0, atol=0)
    torch.testing.assert_close(beta_got, beta_ref, rtol=0, atol=0)
    torch.testing.assert_close(q_got, q_ref, rtol=2e-2, atol=1e-2)
    torch.testing.assert_close(k_got, k_ref, rtol=2e-2, atol=1e-2)
    torch.testing.assert_close(v_got, v_ref, rtol=2e-2, atol=2e-2)
