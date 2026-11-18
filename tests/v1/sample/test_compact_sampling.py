# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for compact top-k and speculative rejection sampling."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.sample.ops.topk_topp_compact import (
    apply_top_k_top_p_and_sample_small_topk_parallel_triton,
    sample_recovered_no_draft_probs_triton,
)
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton
from vllm.v1.sample.rejection_sampler import rejection_sample

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="compact sampling requires CUDA"
)


@torch.inference_mode()
def test_default_sampler_runs_compact_triton(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    sampler = TopKTopPSampler()
    assert sampler.forward.__func__ is TopKTopPSampler.forward_native

    batch, vocab = 8, 1024
    winners = torch.arange(batch, dtype=torch.int64, device="cuda")
    logits = torch.full((batch, vocab), -10.0, device="cuda")
    logits.scatter_(1, winners[:, None], 10.0)
    top_k = torch.ones(batch, dtype=torch.int32, device="cuda")
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        sampled, _ = sampler(logits, {}, top_k, None, top_k_max=1)
        torch.cuda.synchronize()

    torch.testing.assert_close(sampled, winners, rtol=0, atol=0)
    assert any(
        "_compact_masked_topk_kernel" in event.key for event in profile.key_averages()
    )


@torch.inference_mode()
def test_flashinfer_sampler_explicit_opt_in(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    sampler = TopKTopPSampler()
    assert sampler.forward.__func__ is TopKTopPSampler.forward_cuda

    winners = torch.arange(8, dtype=torch.int64, device="cuda")
    logits = torch.full((8, 1024), -10.0, device="cuda")
    logits.scatter_(1, winners[:, None], 10.0)
    top_k = torch.ones(8, dtype=torch.int32, device="cuda")
    sampled, _ = sampler(logits, {}, top_k, None, top_k_max=1)
    torch.testing.assert_close(sampled, winners.to(torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize("top_p", [None, 0.8])
@torch.inference_mode()
def test_compact_sampling_matches_mask_and_graph(top_p: float | None) -> None:
    torch.manual_seed(17)
    batch, vocab = 16, 4096
    logits = torch.randn((batch, vocab), dtype=torch.float32, device="cuda")
    top_k = torch.tensor(
        [1, 2, 4, 8, 16, 32, 64, 3] * 2, dtype=torch.int32, device="cuda"
    )
    p = None if top_p is None else torch.full((batch,), top_p, device="cuda")
    seeds = torch.arange(batch, dtype=torch.int64, device="cuda") + 123
    masked = apply_top_k_top_p_triton(logits.clone(), top_k, p)
    sampled = apply_top_k_top_p_and_sample_small_topk_parallel_triton(
        logits.clone(), top_k, p, seeds, 64
    )
    assert torch.isfinite(masked.gather(1, sampled[:, None])).all()
    assert sampled[0] == logits[0].argmax()
    graph_logits = logits.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_logits.copy_(logits)
        captured = apply_top_k_top_p_and_sample_small_topk_parallel_triton(
            graph_logits, top_k, p, seeds, 64
        )
    graph.replay()
    torch.testing.assert_close(captured, sampled, rtol=0, atol=0)


@torch.inference_mode()
def test_compact_recovered_sampling_matches_target_probabilities() -> None:
    torch.manual_seed(21)
    batch, vocab = 8, 2048
    logits = torch.randn((batch, vocab), dtype=torch.float32, device="cuda")
    top_k = torch.full((batch,), 8, dtype=torch.int32, device="cuda")
    logits = apply_top_k_top_p_triton(logits, top_k, None)
    draft = logits.argmax(dim=-1).to(torch.int32)
    draft[1] = -1
    seeds = torch.arange(batch, dtype=torch.int64, device="cuda") + 67
    recovered, draft_probs = sample_recovered_no_draft_probs_triton(
        logits, draft, seeds, 8
    )
    expected = (
        logits.softmax(-1).gather(1, draft.clamp(min=0).long()[:, None]).flatten()
    )
    expected[1] = 0
    torch.testing.assert_close(draft_probs, expected, rtol=2e-6, atol=2e-7)
    assert torch.isfinite(logits.gather(1, recovered.long()[:, None])).all()
    assert torch.all(recovered != draft)


@torch.inference_mode()
def test_rejection_with_compact_recovery_handles_invalid_draft() -> None:
    batch, vocab = 4, 512
    torch.manual_seed(3)
    logits = torch.randn((batch, vocab), dtype=torch.float32, device="cuda")
    top_k = torch.full((batch,), 8, dtype=torch.int32, device="cuda")
    logits = apply_top_k_top_p_triton(logits, top_k, None)
    draft = logits.argmax(-1).to(torch.int32)
    draft[1] = -1
    bonus = torch.full((batch, 1), 9, dtype=torch.int32, device="cuda")
    uniform = torch.tensor([0.0, 0.0, 0.999999, 0.999999], device="cuda")
    metadata = SimpleNamespace(
        all_greedy=False,
        all_random=True,
        temperature=torch.ones(batch, device="cuda"),
        generators={},
        top_k_max=8,
    )
    with patch(
        "vllm.v1.sample.rejection_sampler.generate_uniform_probs", return_value=uniform
    ):
        out = rejection_sample(
            draft,
            [1] * batch,
            1,
            torch.arange(1, batch + 1, dtype=torch.int32, device="cuda"),
            None,
            logits,
            bonus,
            metadata,
        )
    assert out[0, 0] == draft[0] and out[0, 1] == 9
    assert torch.all(out[1:, 1] == -1)
    assert torch.all(out[1:, 0] != draft[1:])
    assert torch.isfinite(
        logits[torch.arange(batch, device="cuda"), out[:, 0].long()]
    ).all()


@torch.inference_mode()
def test_native_sampler_uses_compact_path_without_logprobs() -> None:
    batch, vocab = 8, 512
    logits = torch.randn((batch, vocab), dtype=torch.float32, device="cuda")
    top_k = torch.full((batch,), 4, dtype=torch.int32, device="cuda")
    sampler = TopKTopPSampler()
    with patch(
        "vllm.v1.sample.ops.topk_topp_sampler."
        "apply_top_k_top_p_and_sample_small_topk_parallel_triton",
        wraps=apply_top_k_top_p_and_sample_small_topk_parallel_triton,
    ) as compact:
        sampled, logprobs = sampler.forward_native(logits.clone(), {}, top_k, None, 4)
    assert compact.call_count == 1
    assert logprobs is None
    assert (logits >= logits.gather(1, sampled[:, None])).sum(dim=1).le(4).all()


@torch.inference_mode()
def test_compact_sampling_retains_all_tied_candidates() -> None:
    batch, vocab = 64, 512
    logits = torch.zeros((batch, vocab), dtype=torch.float32, device="cuda")
    top_k = torch.full((batch,), 4, dtype=torch.int32, device="cuda")
    seeds = torch.arange(batch, dtype=torch.int64, device="cuda") + 41
    sampled = apply_top_k_top_p_and_sample_small_topk_parallel_triton(
        logits.clone(), top_k, None, seeds, 4
    )
    # Top-k masking keeps every token tied at the threshold; compact-buffer
    # overflow must not restrict sampling to its first four entries.
    assert sampled.max() > 4
    assert sampled.unique().numel() > 4
    draft = torch.full((batch,), 300, dtype=torch.int32, device="cuda")
    recovered, probs = sample_recovered_no_draft_probs_triton(logits, draft, seeds, 4)
    torch.testing.assert_close(probs, torch.full_like(probs, 1 / vocab))
    assert (recovered != draft).all()
    assert recovered.max() > 4
