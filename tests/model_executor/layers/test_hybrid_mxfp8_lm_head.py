# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.hybrid_mxfp8_lm_head import (
    _select_indexed_bf16_candidate_tile,
    indexed_bf16_dot,
    release_hybrid_mxfp8_lm_head,
)


@pytest.mark.parametrize(
    ("rows", "candidates", "input_size", "expected"),
    [
        (1, 128, 2048, 1),
        (16, 128, 2048, 4),
        (63, 128, 2048, 4),
        (64, 128, 2048, 4),
        (8, 128, 2048, 4),
        (96, 128, 2048, 4),
        (192, 128, 2048, 4),
        (288, 128, 2048, 4),
        (96, 32, 2048, 1),
        (16, 128, 4096, 4),
        (32, 128, 4096, 8),
        (63, 128, 4096, 4),
        (96, 128, 4096, 2),
    ],
)
def test_indexed_bf16_candidate_tile_dispatch(
    rows: int,
    candidates: int,
    input_size: int,
    expected: int,
) -> None:
    assert _select_indexed_bf16_candidate_tile(rows, candidates, input_size) == expected


def test_release_hybrid_mxfp8_lm_head_drops_registered_buffers() -> None:
    layer = torch.nn.Module()
    weight = torch.empty((8, 4), dtype=torch.float8_e4m3fn)
    scale = torch.empty((32,), dtype=torch.uint8)
    layer.register_buffer("_hybrid_mxfp8_lm_head_weight", weight, persistent=False)
    layer.register_buffer("_hybrid_mxfp8_lm_head_scale", scale, persistent=False)
    layer._hybrid_mxfp8_lm_head_state = object()

    released = release_hybrid_mxfp8_lm_head(layer)

    assert released == weight.nbytes + scale.nbytes
    assert not hasattr(layer, "_hybrid_mxfp8_lm_head_state")
    assert not hasattr(layer, "_hybrid_mxfp8_lm_head_weight")
    assert not hasattr(layer, "_hybrid_mxfp8_lm_head_scale")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "input_size"),
    [(3, 2048), (32, 2048), (192, 2048), (32, 5120)],
)
def test_indexed_bf16_dot_matches_gathered_bmm(rows: int, input_size: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260805)
    hidden = torch.randn(
        (rows, input_size),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    weight = torch.randn(
        (1024, input_size),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    indices = torch.randint(
        0,
        weight.shape[0],
        (rows, 128),
        dtype=torch.int64,
        device="cuda",
        generator=generator,
    )

    actual = indexed_bf16_dot(hidden, weight, indices)
    expected = torch.bmm(weight[indices], hidden.unsqueeze(-1)).squeeze(-1)

    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=0.01,
        atol=0.125,
    )
