# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused post-conv1d preparation for GDN prefill.

Replaces the chain:
    split → rearrange → contiguous * 3 → l2norm * 2 → gating
with a **single Triton kernel** that reads the conv'd mixed_qkv output
and writes directly to q/k/v/g/beta in the target contiguous layout.

"""

from __future__ import annotations

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID


@triton.jit
def _fused_post_conv_kernel(
    # ---- inputs ----
    mixed_qkv_ptr,  # [L, qkv_dim] conv'd output (contiguous)
    a_ptr,  # [L, HV]
    b_ptr,  # [L, HV]
    # ---- params ----
    A_log_ptr,  # [HV]
    dt_bias_ptr,  # [HV]
    # ---- outputs ----
    q_ptr,  # [L, H, K] contiguous
    k_ptr,  # [L, H, K] contiguous
    v_ptr,  # [L, HV, V] contiguous
    g_ptr,  # [L, HV] float32
    beta_ptr,  # [L, HV] float32
    # ---- strides ----
    stride_x_tok,  # qkv_dim
    stride_a_tok,  # HV
    stride_b_tok,  # HV
    stride_q_tok,  # H * K
    stride_k_tok,  # H * K
    stride_v_tok,  # HV * V
    # ---- dims ----
    L,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    APPLY_L2NORM: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    OUTPUT_G_EXP: tl.constexpr,
    CUDA_LIBDEVICE_EXP: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """Single fused kernel for post-conv1d preparation.

    Grid: (ceil(L, BLOCK_T), H + HV)
      - program_id(1) in [0, H):    Q/K head processing + l2norm
      - program_id(1) in [H, H+HV): V head processing + gating
    """
    i_tb = tl.program_id(0)
    i_head = tl.program_id(1)

    HK: tl.constexpr = H * K

    # Move every pointer to the block's first token in int64, so that
    # token * stride does not overflow int32 for large batches.
    t_start = i_tb.to(tl.int64) * BLOCK_T
    mixed_qkv_ptr += t_start * stride_x_tok
    a_ptr += t_start * stride_a_tok
    b_ptr += t_start * stride_b_tok
    q_ptr += t_start * stride_q_tok
    k_ptr += t_start * stride_k_tok
    v_ptr += t_start * stride_v_tok
    g_ptr += t_start * HV
    beta_ptr += t_start * HV

    offs_t = tl.arange(0, BLOCK_T)  # [BLOCK_T], relative to t_start
    mask_t = t_start + offs_t < L

    if i_head < H:
        # ============ Q/K head processing ============
        i_h = i_head
        offs_k = tl.arange(0, BK)  # [BK]
        mask_k = offs_k < K
        mask_2d = mask_t[:, None] & mask_k[None, :]  # [BLOCK_T, BK]

        # Load Q features: mixed_qkv[t, i_h*K + k]
        q_offsets = offs_t[:, None] * stride_x_tok + i_h * K + offs_k[None, :]
        q_f32 = tl.load(mixed_qkv_ptr + q_offsets, mask=mask_2d, other=0).to(tl.float32)

        # Load K features: mixed_qkv[t, HK + i_h*K + k]
        k_offsets = offs_t[:, None] * stride_x_tok + HK + i_h * K + offs_k[None, :]
        k_f32 = tl.load(mixed_qkv_ptr + k_offsets, mask=mask_2d, other=0).to(tl.float32)

        if APPLY_L2NORM:
            q_sq_sum = tl.sum(q_f32 * q_f32, axis=1)  # [BLOCK_T]
            q_inv = 1.0 / tl.sqrt(q_sq_sum + L2NORM_EPS)
            q_f32 = q_f32 * q_inv[:, None]

            k_sq_sum = tl.sum(k_f32 * k_f32, axis=1)
            k_inv = 1.0 / tl.sqrt(k_sq_sum + L2NORM_EPS)
            k_f32 = k_f32 * k_inv[:, None]

        # Store Q
        q_out = offs_t[:, None] * stride_q_tok + i_h * K + offs_k[None, :]
        tl.store(
            q_ptr + q_out,
            q_f32.to(q_ptr.dtype.element_ty),
            mask=mask_2d,
        )

        # Store K
        k_out = offs_t[:, None] * stride_k_tok + i_h * K + offs_k[None, :]
        tl.store(
            k_ptr + k_out,
            k_f32.to(k_ptr.dtype.element_ty),
            mask=mask_2d,
        )
    else:
        # ============ V head + gating processing ============
        i_hv = i_head - H
        offs_v = tl.arange(0, BV)  # [BV]
        mask_v = offs_v < V
        mask_2d = mask_t[:, None] & mask_v[None, :]  # [BLOCK_T, BV]

        V_OFFSET: tl.constexpr = 2 * H * K

        # Load V features: mixed_qkv[t, 2*H*K + i_hv*V + v]
        v_offsets = (
            offs_t[:, None] * stride_x_tok + V_OFFSET + i_hv * V + offs_v[None, :]
        )
        v_vals = tl.load(mixed_qkv_ptr + v_offsets, mask=mask_2d, other=0)

        # Store V
        v_out = offs_t[:, None] * stride_v_tok + i_hv * V + offs_v[None, :]
        tl.store(v_ptr + v_out, v_vals, mask=mask_2d)

        # Gating: one scalar per (token, v-head)
        A_log_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)

        a_offsets = offs_t * stride_a_tok + i_hv
        b_offsets = offs_t * stride_b_tok + i_hv
        a_vals = tl.load(a_ptr + a_offsets, mask=mask_t, other=0).to(tl.float32)
        b_vals = tl.load(b_ptr + b_offsets, mask=mask_t, other=0).to(tl.float32)

        # g = -exp(A_log) * softplus(a + dt_bias)
        x = a_vals + dt_bias_val
        sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
        sp = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
        g_vals = -tl.exp(A_log_val) * sp

        if OUTPUT_G_EXP:
            if CUDA_LIBDEVICE_EXP:
                # Match the previous separate torch.exp before BF16 state updates.
                g_vals = tldevice.exp(g_vals)
            else:
                g_vals = tl.exp(g_vals)

        beta_vals = tl.sigmoid(b_vals)

        gb_offsets = offs_t * HV + i_hv
        tl.store(g_ptr + gb_offsets, g_vals, mask=mask_t)
        tl.store(beta_ptr + gb_offsets, beta_vals, mask=mask_t)


def fused_post_conv_prep(
    conv_output: torch.Tensor,  # [L, qkv_dim] conv'd mixed_qkv
    a: torch.Tensor,  # [L, HV]
    b: torch.Tensor,  # [L, HV]
    A_log: torch.Tensor,  # [HV]
    dt_bias: torch.Tensor,  # [HV]
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    apply_l2norm: bool = True,
    output_g_exp: bool = False,
    _output_buffers: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-conv1d prep: split + l2norm + gating in one kernel.

    Args:
        conv_output: [L, qkv_dim] contiguous conv'd mixed_qkv
        a: [L, HV] gating input
        b: [L, HV] gating input
        A_log: [HV] log decay parameter
        dt_bias: [HV] dt bias parameter
        num_k_heads: number of K heads (H)
        head_k_dim: dimension per K head (K)
        head_v_dim: dimension per V head (V)
        apply_l2norm: whether to L2-normalize q and k
        output_g_exp: if True, output exp(g) instead of g (for FlashInfer)

    Returns:
        q: [L, H, K] contiguous, optionally l2-normalized
        k: [L, H, K] contiguous, optionally l2-normalized
        v: [L, HV, V] contiguous
        g: [L, HV] float32
        beta: [L, HV] float32
    """
    L = conv_output.shape[0]
    qkv_dim = conv_output.shape[1]
    H = num_k_heads
    K = head_k_dim
    V = head_v_dim
    HV = A_log.shape[0]
    dtype = conv_output.dtype
    device = conv_output.device

    assert qkv_dim == 2 * H * K + HV * V, (
        f"qkv_dim={qkv_dim} != 2*H*K + HV*V = {2 * H * K + HV * V}"
    )

    # Allocate outputs in target contiguous layout
    if _output_buffers is None:
        q = torch.empty(L, H, K, dtype=dtype, device=device)
        k = torch.empty(L, H, K, dtype=dtype, device=device)
        v = torch.empty(L, HV, V, dtype=dtype, device=device)
        g = torch.empty(L, HV, dtype=torch.float32, device=device)
        beta = torch.empty(L, HV, dtype=torch.float32, device=device)
    else:
        # The caller owns these per-forward buffers and keys them by shape and dtype.
        q, k, v, g, beta = _output_buffers

    if L == 0:
        return q, k, v, g, beta

    # ---- Kernel config ----
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    BLOCK_T = 16  # tokens per block

    # Single kernel: blocks [0,H) do Q/K, blocks [H, H+HV) do V+gating
    grid = (triton.cdiv(L, BLOCK_T), H + HV)
    _fused_post_conv_kernel[grid](
        mixed_qkv_ptr=conv_output,
        a_ptr=a,
        b_ptr=b,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        q_ptr=q,
        k_ptr=k,
        v_ptr=v,
        g_ptr=g,
        beta_ptr=beta,
        stride_x_tok=conv_output.stride(0),
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        stride_q_tok=q.stride(0),
        stride_k_tok=k.stride(0),
        stride_v_tok=v.stride(0),
        L=L,
        H=H,
        HV=HV,
        K=K,
        V=V,
        APPLY_L2NORM=apply_l2norm,
        L2NORM_EPS=1e-6,
        OUTPUT_G_EXP=output_g_exp,
        CUDA_LIBDEVICE_EXP=current_platform.is_cuda(),
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_T=BLOCK_T,
        BK=BK,
        BV=BV,
        num_warps=4,
        num_stages=2,
    )

    return q, k, v, g, beta


@triton.jit
def _fused_conv1d_post_conv_kernel(
    x_ptr,  # [L_total, qkv_dim]
    w_ptr,  # [qkv_dim, 4]
    bias_ptr,  # [qkv_dim] (unused when HAS_BIAS=False)
    conv_states_ptr,  # [num_cache_lines, qkv_dim, state_len]
    cache_indices_ptr,  # [batch]
    has_initial_states_ptr,  # [batch]
    query_start_loc_ptr,  # [batch + 1]
    batch_ptr,  # [num_chunks]
    token_chunk_offset_ptr,  # [num_chunks]
    a_ptr,  # [L_total, HV]
    b_ptr,  # [L_total, HV]
    A_log_ptr,  # [HV]
    dt_bias_ptr,  # [HV]
    q_ptr,  # [L_prefill, H, K]
    k_ptr,  # [L_prefill, H, K]
    v_ptr,  # [L_prefill, HV, V]
    g_ptr,  # [L_prefill, HV]
    beta_ptr,  # [L_prefill, HV]
    out_tok_offset: tl.int64,
    stride_x_tok: tl.int64,
    stride_x_dim: tl.int64,
    stride_w_dim: tl.int64,
    stride_w_width: tl.constexpr,
    stride_cs_seq: tl.int64,
    stride_cs_dim: tl.int64,
    stride_cs_tok: tl.int64,
    stride_a_tok: tl.int64,
    stride_a_hv: tl.int64,
    stride_b_tok: tl.int64,
    stride_b_hv: tl.int64,
    stride_q_tok: tl.int64,
    stride_k_tok: tl.int64,
    stride_v_tok: tl.int64,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    APPLY_L2NORM: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    OUTPUT_G_EXP: tl.constexpr,
    CUDA_LIBDEVICE_EXP: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    PAD_ID: tl.constexpr,
    NULL_ID: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BD: tl.constexpr,
):
    """Fused width-4 causal conv1d + SiLU + split + L2-norm + gating for prefill.

    Grid: (2 * H + HV, num_chunks)
      - program_id(0) in [0, H):        Q head conv1d + L2-norm + conv_state
      - program_id(0) in [H, 2*H):      K head conv1d + L2-norm + conv_state
      - program_id(0) in [2*H, 2*H+HV): V head conv1d + gating + conv_state
    """
    i_head = tl.program_id(0)
    pid_chunk = tl.program_id(1)

    idx_seq = tl.load(batch_ptr + pid_chunk).to(tl.int64)
    if idx_seq == PAD_ID:
        return
    chunk_offset = tl.load(token_chunk_offset_ptr + pid_chunk).to(tl.int64)

    conv_state_idx = tl.load(cache_indices_ptr + idx_seq).to(tl.int64)
    if HAS_NULL_BLOCK:
        if conv_state_idx == NULL_ID:
            return

    seq_start = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    seq_end = tl.load(query_start_loc_ptr + idx_seq + 1).to(tl.int64)
    seqlen = seq_end - seq_start

    token_offset = chunk_offset * BLOCK_M
    segment_len = tl.minimum(BLOCK_M, seqlen - token_offset)
    if segment_len <= 0:
        return

    HK: tl.constexpr = H * K
    is_q = i_head < H
    is_k = (i_head >= H) & (i_head < 2 * H)
    is_v = i_head >= 2 * H

    if is_q:
        dim_start = i_head * K
        head_dim = K
    elif is_k:
        dim_start = HK + (i_head - H) * K
        head_dim = K
    else:
        dim_start = 2 * HK + (i_head - 2 * H) * V
        head_dim = V

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < head_dim
    idx_feats = dim_start + offs_d

    x_base = x_ptr + seq_start * stride_x_tok + idx_feats * stride_x_dim
    cs_base = (
        conv_states_ptr
        + conv_state_idx * stride_cs_seq
        + idx_feats * stride_cs_dim
    )
    w_base = w_ptr + idx_feats * stride_w_dim
    cs_dtype = conv_states_ptr.dtype.element_ty

    # Load prior 3 tokens and update conv_state on chunk 0.
    if chunk_offset == 0:
        load_init = tl.load(has_initial_states_ptr + idx_seq).to(tl.int1)
        if load_init:
            col0 = tl.load(cs_base + 0 * stride_cs_tok, mask=mask_d, other=0.0)
            col1 = tl.load(cs_base + 1 * stride_cs_tok, mask=mask_d, other=0.0)
            col2 = tl.load(cs_base + 2 * stride_cs_tok, mask=mask_d, other=0.0)
        else:
            col0 = tl.zeros((BD,), dtype=cs_dtype)
            col1 = tl.zeros((BD,), dtype=cs_dtype)
            col2 = tl.zeros((BD,), dtype=cs_dtype)

        if seqlen >= 3:
            last0 = tl.load(
                x_base + (seqlen - 3) * stride_x_tok, mask=mask_d, other=0.0
            ).to(cs_dtype)
            last1 = tl.load(
                x_base + (seqlen - 2) * stride_x_tok, mask=mask_d, other=0.0
            ).to(cs_dtype)
            last2 = tl.load(
                x_base + (seqlen - 1) * stride_x_tok, mask=mask_d, other=0.0
            ).to(cs_dtype)
            tl.store(cs_base + 0 * stride_cs_tok, last0, mask=mask_d)
            tl.store(cs_base + 1 * stride_cs_tok, last1, mask=mask_d)
            tl.store(cs_base + 2 * stride_cs_tok, last2, mask=mask_d)
        elif seqlen == 2:
            last1 = tl.load(x_base + 0 * stride_x_tok, mask=mask_d, other=0.0).to(
                cs_dtype
            )
            last2 = tl.load(x_base + 1 * stride_x_tok, mask=mask_d, other=0.0).to(
                cs_dtype
            )
            tl.store(cs_base + 0 * stride_cs_tok, col2, mask=mask_d)
            tl.store(cs_base + 1 * stride_cs_tok, last1, mask=mask_d)
            tl.store(cs_base + 2 * stride_cs_tok, last2, mask=mask_d)
        elif seqlen == 1:
            last2 = tl.load(x_base + 0 * stride_x_tok, mask=mask_d, other=0.0).to(
                cs_dtype
            )
            tl.store(cs_base + 0 * stride_cs_tok, col1, mask=mask_d)
            tl.store(cs_base + 1 * stride_cs_tok, col2, mask=mask_d)
            tl.store(cs_base + 2 * stride_cs_tok, last2, mask=mask_d)
    else:
        prior_base = x_base + token_offset * stride_x_tok
        col0 = tl.load(
            prior_base - 3 * stride_x_tok, mask=mask_d, other=0.0, cache_modifier=".ca"
        )
        col1 = tl.load(
            prior_base - 2 * stride_x_tok, mask=mask_d, other=0.0, cache_modifier=".ca"
        )
        col2 = tl.load(
            prior_base - 1 * stride_x_tok, mask=mask_d, other=0.0, cache_modifier=".ca"
        )

    w0 = tl.load(w_base + 0 * stride_w_width, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_width, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_width, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_width, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias_val = tl.load(bias_ptr + idx_feats, mask=mask_d, other=0.0).to(tl.float32)
    else:
        bias_val = tl.zeros((BD,), dtype=tl.float32)

    c0 = col0.to(tl.float32)
    c1 = col1.to(tl.float32)
    c2 = col2.to(tl.float32)

    tok_start = seq_start + token_offset
    out_tok_start = tok_start - out_tok_offset
    x_chunk = x_ptr + tok_start * stride_x_tok + idx_feats * stride_x_dim
    out_dtype = q_ptr.dtype.element_ty

    if is_q:
        out_chunk = q_ptr + out_tok_start * stride_q_tok + i_head * K + offs_d
        stride_out_tok = stride_q_tok
    elif is_k:
        out_chunk = k_ptr + out_tok_start * stride_k_tok + (i_head - H) * K + offs_d
        stride_out_tok = stride_k_tok
    else:
        i_hv = i_head - 2 * H
        out_chunk = v_ptr + out_tok_start * stride_v_tok + i_hv * V + offs_d
        stride_out_tok = stride_v_tok

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < segment_len
        A_log_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
        a_vals = tl.load(
            a_ptr + (tok_start + offs_m) * stride_a_tok + i_hv * stride_a_hv,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        b_vals = tl.load(
            b_ptr + (tok_start + offs_m) * stride_b_tok + i_hv * stride_b_hv,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        x_sp = a_vals + dt_bias_val
        sp = tl.where(
            x_sp > 0,
            x_sp + tl.log(1.0 + tl.exp(-x_sp)),
            tl.log(1.0 + tl.exp(x_sp)),
        )
        sp = tl.where(x_sp <= SOFTPLUS_THRESHOLD, sp, x_sp)
        g_vals = -tl.exp(A_log_val) * sp
        if OUTPUT_G_EXP:
            if CUDA_LIBDEVICE_EXP:
                g_vals = tldevice.exp(g_vals)
            else:
                g_vals = tl.exp(g_vals)
        beta_vals = tl.sigmoid(b_vals)
        gb_offs = (out_tok_start + offs_m) * HV + i_hv
        tl.store(g_ptr + gb_offs, g_vals, mask=mask_m)
        tl.store(beta_ptr + gb_offs, beta_vals, mask=mask_m)

    do_l2 = APPLY_L2NORM and (not is_v)

    for idx_t in range(segment_len):
        c3 = tl.load(x_chunk + idx_t * stride_x_tok, mask=mask_d, other=0.0).to(
            tl.float32
        )
        acc = bias_val + c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3
        c0 = c1
        c1 = c2
        c2 = c3
        if SILU_ACTIVATION:
            acc = acc * tl.sigmoid(acc)
        if do_l2:
            acc = tl.where(mask_d, acc, 0.0)
            sq_sum = tl.sum(acc * acc, axis=0)
            acc = acc * tl.rsqrt(sq_sum + L2NORM_EPS)
        tl.store(out_chunk + idx_t * stride_out_tok, acc.to(out_dtype), mask=mask_d)


def fused_causal_conv1d_post_conv_prep(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    batch_ptr: torch.Tensor,
    token_chunk_offset_ptr: torch.Tensor,
    num_chunks: int,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    activation: str | bool | None = "silu",
    apply_l2norm: bool = True,
    output_g_exp: bool = False,
    out_tok_offset: int = 0,
    block_m: int = 8,
    pad_slot_id: int = PAD_SLOT_ID,
    null_block_id: int = NULL_BLOCK_ID,
    _output_buffers: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused width-4 causal conv1d + SiLU + post-conv prep for GDN prefill.

    Reads pre-conv ``x`` once without materializing the intermediate conv output,
    updates ``conv_states`` in place for the prefill sequences, and writes
    contiguous ``(q, k, v, g, beta)`` directly.
    """
    L_total, qkv_dim = x.shape
    L_prefill = L_total - out_tok_offset
    H = num_k_heads
    K = head_k_dim
    V = head_v_dim
    HV = A_log.shape[0]
    dtype = x.dtype
    device = x.device

    assert qkv_dim == 2 * H * K + HV * V, (
        f"qkv_dim={qkv_dim} != 2*H*K + HV*V = {2 * H * K + HV * V}"
    )
    assert weight.shape == (qkv_dim, 4), f"Expected width=4 weight, got {weight.shape}"

    if _output_buffers is None:
        q = torch.empty(L_prefill, H, K, dtype=dtype, device=device)
        k = torch.empty(L_prefill, H, K, dtype=dtype, device=device)
        v = torch.empty(L_prefill, HV, V, dtype=dtype, device=device)
        g = torch.empty(L_prefill, HV, dtype=torch.float32, device=device)
        beta = torch.empty(L_prefill, HV, dtype=torch.float32, device=device)
    else:
        q, k, v, g, beta = _output_buffers

    if L_prefill == 0 or num_chunks == 0:
        return q, k, v, g, beta

    silu = (activation is True) or (activation in ("silu", "swish"))
    BD = triton.next_power_of_2(max(K, V))
    grid = (2 * H + HV, num_chunks)
    _fused_conv1d_post_conv_kernel[grid](
        x_ptr=x,
        w_ptr=weight,
        bias_ptr=bias if bias is not None else x,
        conv_states_ptr=conv_states,
        cache_indices_ptr=cache_indices,
        has_initial_states_ptr=has_initial_state,
        query_start_loc_ptr=query_start_loc,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=token_chunk_offset_ptr,
        a_ptr=a,
        b_ptr=b,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        q_ptr=q,
        k_ptr=k,
        v_ptr=v,
        g_ptr=g,
        beta_ptr=beta,
        out_tok_offset=out_tok_offset,
        stride_x_tok=x.stride(0),
        stride_x_dim=x.stride(1),
        stride_w_dim=weight.stride(0),
        stride_w_width=weight.stride(1),
        stride_cs_seq=conv_states.stride(0),
        stride_cs_dim=conv_states.stride(1),
        stride_cs_tok=conv_states.stride(2),
        stride_a_tok=a.stride(0),
        stride_a_hv=a.stride(1),
        stride_b_tok=b.stride(0),
        stride_b_hv=b.stride(1),
        stride_q_tok=q.stride(0),
        stride_k_tok=k.stride(0),
        stride_v_tok=v.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        HAS_BIAS=bias is not None,
        SILU_ACTIVATION=silu,
        APPLY_L2NORM=apply_l2norm,
        L2NORM_EPS=1e-6,
        OUTPUT_G_EXP=output_g_exp,
        CUDA_LIBDEVICE_EXP=current_platform.is_cuda(),
        SOFTPLUS_THRESHOLD=20.0,
        PAD_ID=pad_slot_id,
        NULL_ID=null_block_id,
        HAS_NULL_BLOCK=null_block_id is not None,
        BLOCK_M=block_m,
        BD=BD,
        num_warps=2,
        num_stages=2,
    )

    return q, k, v, g, beta
