# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.argmax_triton import indexed_argmax_triton
from vllm.model_executor.layers.hybrid_lm_head_utils import _candidate_count_for_topk
from vllm.model_executor.layers.hybrid_nvfp4_lm_head import (
    _global_scale,
    get_hybrid_nvfp4_lm_head,
    prepare_hybrid_nvfp4_lm_head,
    warmup_hybrid_nvfp4_lm_head_kernels,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_b12x_gemm


def test_nvfp4_scale_and_candidate_width():
    assert _global_scale(torch.zeros(2, 4, dtype=torch.bfloat16)).item() == 1
    values = torch.tensor([-4.0, 1.0], dtype=torch.bfloat16)
    assert _global_scale(values).item() == 2688.0 / 4
    assert _candidate_count_for_topk(128, 1, output_size=4096) == 128
    assert _candidate_count_for_topk(128, 40, output_size=4096) == 512
    assert _candidate_count_for_topk(128, 200, output_size=4096) == 1024


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability(120)
    or not has_flashinfer_b12x_gemm(),
    reason="requires SM120 and FlashInfer b12x",
)
@torch.inference_mode()
def test_nvfp4_graph_replay_with_changing_inputs(monkeypatch):
    monkeypatch.setenv("VLLM_HYBRID_NVFP4_LM_HEAD_USE_FLASHINFER_TOPK", "1")
    torch.manual_seed(42)
    head = torch.nn.Module()
    head.weight = torch.nn.Parameter(
        torch.randn(512, 256, device="cuda", dtype=torch.bfloat16),
        requires_grad=False,
    )
    assert prepare_hybrid_nvfp4_lm_head(head, candidates=128)
    state = get_hybrid_nvfp4_lm_head(head)
    assert state is not None
    warmup_hybrid_nvfp4_lm_head_kernels(state, head.weight, 1)
    state.capture_head_graphs(head.weight, 2)
    graphs = state._head_graphs
    assert graphs is not None
    retained = []
    for rows in (1, 2, 1):
        hidden = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
        state._head_graphs = None
        coarse = state.coarse_logits(hidden, None)
        selected = state.select_candidates(coarse, top_k=1)
        refined = state.refine_logits(hidden, head.weight, selected, None)
        _, expected = indexed_argmax_triton(refined, selected)
        state._head_graphs = graphs
        actual = state.replay_greedy(hidden, head.weight)
        assert actual is not None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        retained.append((actual, expected))
    assert graphs.replay_counts["greedy"] == 3
    for actual, expected in retained:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert state.replay_greedy(hidden, head.weight.clone()) is None
    with graphs.lock:
        assert state.replay_greedy(hidden, head.weight) is None
