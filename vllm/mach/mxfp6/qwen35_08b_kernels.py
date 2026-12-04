# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preserve BF16 operation boundaries while fusing activation quantization."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _store_quant(
    v, Q, SF, row, cols, M, K: tl.constexpr, R: tl.constexpr, C: tl.constexpr
):
    blocks = tl.reshape(v, (R, C // 32, 32))
    amax = tl.max(tl.abs(blocks), axis=2)
    scale = tl.minimum(
        tl.maximum(tl.ceil(tl.log2(amax * (1.0 / 448.0))) + 127.0, 0.0), 254.0
    )
    reciprocal = tl.exp2(127.0 - scale)
    q = tl.reshape(blocks * reciprocal[:, :, None], (R, C))
    tl.store(
        Q + row[:, None] * K + cols[None, :],
        q,
        (row[:, None] < M) & (cols[None, :] < K),
    )
    group = tl.min(cols, axis=0) // 32 + tl.arange(0, C // 32)
    offsets = (
        (
            (row[:, None] // 128 * tl.cdiv(K // 32, 4) + group[None, :] // 4) * 32
            + row[:, None] % 32
        )
        * 4
        + (row[:, None] % 128) // 32
    ) * 4 + group[None, :] % 4
    tl.store(
        SF + offsets,
        scale.to(tl.uint8),
        (row[:, None] < M) & (group[None, :] < K // 32),
    )


@triton.jit(do_not_specialize=["M"])
def _bias_gelu(
    X,
    B,
    Q,
    SF,
    M,
    K: tl.constexpr,
    TANH: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.program_id(1) * C + tl.arange(0, C)
    x = tl.load(
        X + rows[:, None] * K + cols[None, :],
        (rows[:, None] < M) & (cols[None, :] < K),
        0,
    ).to(tl.float32)
    bias = tl.load(B + cols, cols < K, 0).to(tl.float32)
    x = (x + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    if TANH:
        y = (
            0.5
            * x
            * (
                1.0
                + tl.extra.cuda.libdevice.tanh(
                    0.7978845608028654 * (x + 0.044715 * x * x * x)
                )
            )
        )
    else:
        y = 0.5 * x * (1.0 + tl.extra.cuda.libdevice.erf(x * 0.7071067811865476))
    y = y.to(tl.bfloat16).to(tl.float32)
    _store_quant(y, Q, SF, rows, cols, M, K, R, C)


def allocate(x):
    k = x.shape[-1]
    m = x.numel() // k
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty(
        triton.cdiv(m, 128) * 128 * triton.cdiv(k // 32, 4) * 4,
        device=x.device,
        dtype=torch.uint8,
    )
    return q, sf, m, k


def bias_gelu_quant(x, bias, tanh=True):
    q, sf, m, k = allocate(x)
    _bias_gelu[(triton.cdiv(m, 4), triton.cdiv(k, 128))](
        x, bias, q, sf, m, k, tanh, 4, 128, num_warps=4, enable_fp_fusion=False
    )
    return q, sf, x.shape


@triton.jit(do_not_specialize=["M"])
def _residual_bias_layer_norm_quant(
    RES,
    X,
    PB,
    W,
    B,
    Q,
    SF,
    M,
    K: tl.constexpr,
    EPS: tl.constexpr,
    HAS_PB: tl.constexpr,
    C: tl.constexpr,
):
    row = tl.program_id(0) + tl.arange(0, 1)
    cols = tl.arange(0, C)
    col_mask = cols < K
    mask = (row[:, None] < M) & col_mask[None, :]
    offs = row[:, None] * K + cols[None, :]

    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_PB:
        pb = tl.load(PB + cols, mask=col_mask, other=0.0).to(tl.float32)
        x = (x + pb[None, :]).to(tl.bfloat16).to(tl.float32)
    res = tl.load(RES + offs, mask=mask, other=0.0).to(tl.float32)
    res_bf16 = (res + x).to(tl.bfloat16)
    tl.store(RES + offs, res_bf16, mask=mask)

    r = tl.where(col_mask[None, :], res_bf16.to(tl.float32), 0.0)
    mean = tl.sum(r, axis=1) / K
    centered = tl.where(col_mask[None, :], r - mean[:, None], 0.0)
    variance = tl.sum(centered * centered, axis=1) / K
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=col_mask, other=0.0).to(tl.float32)
    y = (
        (centered * tl.rsqrt(variance[:, None] + EPS) * w[None, :] + b[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    y = tl.where(col_mask[None, :], y, 0.0)
    _store_quant(y, Q, SF, row, cols, M, K, 1, C)


def residual_bias_layer_norm_quant(residual, x, proj_bias, ln_weight, ln_bias, eps):
    """Update residual in-place with x (+ proj_bias), apply LayerNorm, and quantize."""
    q, sf, m, k = allocate(residual)
    has_pb = proj_bias is not None
    _residual_bias_layer_norm_quant[(m,)](
        residual,
        x,
        proj_bias if has_pb else ln_bias,
        ln_weight,
        ln_bias,
        q,
        sf,
        m,
        k,
        eps,
        has_pb,
        triton.next_power_of_2(k),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, sf, residual.shape


@triton.jit(do_not_specialize=["M_OUT"])
def _residual_bias_layer_norm_merge_quant(
    RES,
    X,
    PB,
    W,
    B,
    Q,
    SF,
    M_OUT,
    K_IN: tl.constexpr,
    K_OUT: tl.constexpr,
    EPS: tl.constexpr,
    C_IN: tl.constexpr,
):
    # Each program produces 1 merged output row of K_OUT = 4 * K_IN from 4 input rows.
    out_row = tl.program_id(0)
    cols = tl.arange(0, C_IN)
    col_mask = cols < K_IN
    pb = tl.load(PB + cols, mask=col_mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=col_mask, other=0.0).to(tl.float32)
    row_vec = out_row + tl.arange(0, 1)

    for sub in tl.static_range(4):
        in_row = out_row * 4 + sub
        offs = in_row * K_IN + cols
        x = tl.load(X + offs, mask=col_mask, other=0.0).to(tl.float32)
        x = (x + pb).to(tl.bfloat16).to(tl.float32)
        res = tl.load(RES + offs, mask=col_mask, other=0.0).to(tl.float32)
        r = tl.where(col_mask, (res + x).to(tl.bfloat16).to(tl.float32), 0.0)
        mean = tl.sum(r, axis=0) / K_IN
        centered = tl.where(col_mask, r - mean, 0.0)
        variance = tl.sum(centered * centered, axis=0) / K_IN
        y = (centered * tl.rsqrt(variance + EPS) * w + b).to(tl.bfloat16).to(tl.float32)
        y = tl.where(col_mask, y, 0.0)
        out_cols = sub * K_IN + cols
        # Quantize the valid K_IN (= 24 * 32) columns of this sub-slice directly
        # into (M_OUT, K_OUT) at column offset sub * K_IN.
        blocks = tl.reshape(y, (1, C_IN // 32, 32))
        amax = tl.max(tl.abs(blocks), axis=2)
        scale = tl.minimum(
            tl.maximum(tl.ceil(tl.log2(amax * (1.0 / 448.0))) + 127.0, 0.0), 254.0
        )
        reciprocal = tl.exp2(127.0 - scale)
        q = tl.reshape(blocks * reciprocal[:, :, None], (1, C_IN))
        tl.store(
            Q + row_vec[:, None] * K_OUT + out_cols[None, :],
            q,
            (row_vec[:, None] < M_OUT) & col_mask[None, :],
        )
        group = sub * (K_IN // 32) + tl.arange(0, C_IN // 32)
        group_mask = tl.arange(0, C_IN // 32) < (K_IN // 32)
        sf_offs = (
            (
                (
                    row_vec[:, None] // 128 * tl.cdiv(K_OUT // 32, 4)
                    + group[None, :] // 4
                )
                * 32
                + row_vec[:, None] % 32
            )
            * 4
            + (row_vec[:, None] % 128) // 32
        ) * 4 + group[None, :] % 4
        tl.store(
            SF + sf_offs,
            scale.to(tl.uint8),
            (row_vec[:, None] < M_OUT) & group_mask[None, :],
        )


def residual_bias_layer_norm_merge_quant(
    residual, x, proj_bias, ln_weight, ln_bias, eps
):
    """Fuse final residual+bias, pre-shuffle LayerNorm, 4x merge, and MXFP8 quant."""
    k_in = residual.shape[-1]
    m_in = residual.numel() // k_in
    assert m_in % 4 == 0 and k_in % 32 == 0
    m_out = m_in // 4
    k_out = k_in * 4
    q = torch.empty((m_out, k_out), device=residual.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty(
        triton.cdiv(m_out, 128) * 128 * triton.cdiv(k_out // 32, 4) * 4,
        device=residual.device,
        dtype=torch.uint8,
    )
    _residual_bias_layer_norm_merge_quant[(m_out,)](
        residual,
        x,
        proj_bias,
        ln_weight,
        ln_bias,
        q,
        sf,
        m_out,
        k_in,
        k_out,
        eps,
        triton.next_power_of_2(k_in),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, sf, (m_out, k_out)


@triton.jit(do_not_specialize=["SEQ"])
def _qkv_bias_rope_inplace(
    QKV,
    BIAS,
    COS,
    SIN,
    SEQ,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_th = tl.program_id(1)
    qkv_idx = pid_th // NUM_HEADS  # 0=Q, 1=K, 2=V
    head_idx = pid_th % NUM_HEADS

    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    d = tl.arange(0, HALF_DIM)
    s_mask = s < SEQ
    mask = s_mask[:, None] & (d[None, :] < HALF_DIM)

    stride_s = 3 * NUM_HEADS * HEAD_DIM
    base_col = (qkv_idx * NUM_HEADS + head_idx) * HEAD_DIM
    ptr0 = QKV + s[:, None] * stride_s + base_col + d[None, :]
    ptr1 = ptr0 + HALF_DIM

    b0 = tl.load(BIAS + base_col + d).to(tl.float32)
    b1 = tl.load(BIAS + base_col + HALF_DIM + d).to(tl.float32)
    x0 = (tl.load(ptr0, mask=mask, other=0.0).to(tl.float32) + b0[None, :]).to(
        tl.bfloat16
    )
    x1 = (tl.load(ptr1, mask=mask, other=0.0).to(tl.float32) + b1[None, :]).to(
        tl.bfloat16
    )

    if qkv_idx < 2:
        cs_offs = s[:, None] * HALF_DIM + d[None, :]
        cos = tl.load(COS + cs_offs, mask=mask, other=1.0).to(tl.float32)
        sin = tl.load(SIN + cs_offs, mask=mask, other=0.0).to(tl.float32)
        x0_f = x0.to(tl.float32)
        x1_f = x1.to(tl.float32)
        o0 = (x0_f * cos - x1_f * sin).to(tl.bfloat16)
        o1 = (x0_f * sin + x1_f * cos).to(tl.bfloat16)
        tl.store(ptr0, o0, mask=mask)
        tl.store(ptr1, o1, mask=mask)
    else:
        tl.store(ptr0, x0, mask=mask)
        tl.store(ptr1, x1, mask=mask)


def qkv_bias_rope_(qkv, bias, cos, sin, num_heads, head_dim):
    """In-place fuse QKV bias add and NeoX RoPE on Q and K."""
    seq = qkv.shape[0]
    half_dim = head_dim // 2
    assert cos.shape[-1] == half_dim and sin.shape[-1] == half_dim
    block_s = 16
    _qkv_bias_rope_inplace[(triton.cdiv(seq, block_s), 3 * num_heads)](
        qkv,
        bias,
        cos.contiguous(),
        sin.contiguous(),
        seq,
        num_heads,
        head_dim,
        half_dim,
        block_s,
        num_warps=4,
    )
    return qkv


@triton.jit
def _lookup(X, LUT, Y, N, CHANNEL_SIZE: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + offset, offset < N, 0).to(tl.int32)
    channel = offset // CHANNEL_SIZE % 3
    result = tl.load(LUT + channel * 256 + value)
    tl.store(Y + offset, result, offset < N)


def normalize_pixels(x, lut):
    assert x.dtype == torch.uint8 and x.ndim == 2 and x.is_contiguous()
    assert x.shape[1] % 3 == 0
    out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    _lookup[(triton.cdiv(x.numel(), 1024),)](
        x, lut, out, x.numel(), x.shape[1] // 3, 1024
    )
    return out


@triton.jit(do_not_specialize=["M"])
def _gdn_gated_rms_norm_quant_kernel(
    X,
    Z,
    W,
    Q,
    SF,
    stride_x_tok: tl.int64,
    stride_z_tok: tl.int64,
    M,
    EPS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    row_base = tl.program_id(0).to(tl.int64) * R
    head = tl.program_id(1).to(tl.int64)
    rows = row_base + tl.arange(0, R)
    cols = tl.arange(0, D)
    row_mask = rows < M
    mask = row_mask[:, None]

    x_ptrs = X + rows[:, None] * stride_x_tok + head * D + cols[None, :]
    z_ptrs = Z + rows[:, None] * stride_z_tok + head * D + cols[None, :]

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    var = tl.sum(x * x, axis=1) / D
    y = x * tl.rsqrt(var[:, None] + EPS) * w[None, :]

    z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
    y = y * (z * tl.sigmoid(z))
    y = y.to(tl.bfloat16).to(tl.float32)

    K: tl.constexpr = H * D
    out_cols = head * D + cols
    blocks = tl.reshape(y, (R, D // 32, 32))
    amax = tl.max(tl.abs(blocks), axis=2)
    scale = tl.minimum(
        tl.maximum(tl.ceil(tl.log2(amax * (1.0 / 448.0))) + 127.0, 0.0), 254.0
    )
    reciprocal = tl.exp2(127.0 - scale)
    q = tl.reshape(blocks * reciprocal[:, :, None], (R, D))
    tl.store(Q + rows[:, None] * K + out_cols[None, :], q, mask=mask)

    group = head * (D // 32) + tl.arange(0, D // 32)
    num_k_tiles: tl.constexpr = (K // 32 + 3) // 4
    offsets = (
        (
            (rows[:, None] // 128 * num_k_tiles + group[None, :] // 4) * 32
            + rows[:, None] % 32
        )
        * 4
        + (rows[:, None] % 128) // 32
    ) * 4 + group[None, :] % 4
    tl.store(SF + offsets, scale.to(tl.uint8), mask=row_mask[:, None])


def gdn_gated_rms_norm_quant(core, z, weight, eps):
    """Fuse GDN per-head RMSNormGated(core, z) with MXFP8 quantization."""
    m, h, d = core.shape
    k = h * d
    if not core.is_contiguous():
        core = core.contiguous()
    if z.stride(-1) != 1 or z.stride(1) != d:
        z = z.contiguous()
    q = torch.empty((m, k), device=core.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty(
        triton.cdiv(m, 128) * 128 * triton.cdiv(k // 32, 4) * 4,
        device=core.device,
        dtype=torch.uint8,
    )
    if m == 0:
        return q, sf
    rows_per_cta = 2 if m >= 16 else 1
    num_warps = 2 if rows_per_cta == 2 else 1
    _gdn_gated_rms_norm_quant_kernel[(triton.cdiv(m, rows_per_cta), h)](
        core,
        z,
        weight,
        q,
        sf,
        core.stride(0),
        z.stride(0),
        m,
        eps,
        h,
        d,
        rows_per_cta,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return q, sf


@triton.jit(do_not_specialize=["M"])
def _add_gemma_rmsnorm_quant_kernel(
    X,
    RES,
    GAMMA,
    RES_OUT,
    Q,
    SF,
    M,
    K: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)
    offs = row * K + cols

    x = tl.load(X + offs).to(tl.float32)
    res = tl.load(RES + offs).to(tl.float32)
    h = x + res
    tl.store(RES_OUT + offs, h.to(RES_OUT.dtype.element_ty))

    var = tl.sum(h * h, axis=0) / K
    gamma = tl.load(GAMMA + cols).to(tl.float32)
    y = (h * tl.rsqrt(var + EPS) * gamma).to(tl.bfloat16).to(tl.float32)

    groups: tl.constexpr = K // 32
    blocks = tl.reshape(y, (groups, 32))
    amax = tl.max(tl.abs(blocks), axis=1)
    scale = tl.minimum(
        tl.maximum(tl.ceil(tl.log2(amax * (1.0 / 448.0))) + 127.0, 0.0), 254.0
    )
    reciprocal = tl.exp2(127.0 - scale)
    q = tl.reshape(blocks * reciprocal[:, None], (K,))
    tl.store(Q + offs, q)

    group = tl.arange(0, groups)
    num_k_tiles: tl.constexpr = (groups + 3) // 4
    sf_offs = (
        ((row // 128 * num_k_tiles + group // 4) * 32 + row % 32) * 4
        + (row % 128) // 32
    ) * 4 + group % 4
    tl.store(SF + sf_offs, scale.to(tl.uint8))


def add_gemma_rmsnorm_quant(x, residual, gamma, eps):
    """Fuse residual add + GemmaRMSNorm (pre-added gamma=w+1) + MXFP8 quant."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    q, sf, m, k = allocate(x)
    res_out = torch.empty_like(residual)
    if m == 0:
        return q, sf, res_out
    _add_gemma_rmsnorm_quant_kernel[(m,)](
        x,
        residual,
        gamma,
        res_out,
        q,
        sf,
        m,
        k,
        eps,
        num_warps=2,
        enable_fp_fusion=False,
    )
    return q, sf, res_out


@triton.jit(do_not_specialize=["M"])
def _sigmoid_gate_quant_kernel(
    X,
    G,
    Q,
    SF,
    stride_x_tok: tl.int64,
    stride_g_tok: tl.int64,
    M,
    K: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    cols = tl.program_id(1).to(tl.int64) * C + tl.arange(0, C)
    mask = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(X + rows[:, None] * stride_x_tok + cols[None, :], mask=mask, other=0.0)
    g = tl.load(G + rows[:, None] * stride_g_tok + cols[None, :], mask=mask, other=0.0)
    y = (x.to(tl.float32) * tl.sigmoid(g.to(tl.float32))).to(tl.bfloat16).to(tl.float32)
    _store_quant(y, Q, SF, rows, cols, M, K, R, C)


def sigmoid_gate_quant(x, gate):
    """Fuse ``x * sigmoid(gate)`` with MXFP8 quantization."""
    if x.stride(-1) != 1:
        x = x.contiguous()
    if gate.stride(-1) != 1:
        gate = gate.contiguous()
    q, sf, m, k = allocate(x)
    if m == 0:
        return q, sf
    _sigmoid_gate_quant_kernel[(triton.cdiv(m, 4), triton.cdiv(k, 128))](
        x,
        gate,
        q,
        sf,
        x.stride(0),
        gate.stride(0),
        m,
        k,
        4,
        128,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, sf
