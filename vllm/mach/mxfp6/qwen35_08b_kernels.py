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
