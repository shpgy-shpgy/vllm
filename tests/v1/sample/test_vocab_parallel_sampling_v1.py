# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.worker.gpu.vocab_parallel_sampling_v1 import (
    _presence_inputs,
    try_sample,
)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("candidate_ids", "expected"),
    [
        (
            [[11, 101], [12, 102], [31, 103], [21, 104], [41, 105]],
            [[11, 12, 31], [21, 41, -1]],
        ),
        (
            [[51, 101], [52, 102], [31, 103], [61, 104], [41, 105]],
            [[51, -1, -1], [61, -1, -1]],
        ),
    ],
)
def test_v1_compact_rejection_accepts_and_rejects(candidate_ids, expected):
    device = torch.device("cuda")
    metadata = SpecDecodeMetadata.make_dummy([[11, 12], [21]], device)
    metadata.target_logits_indices = torch.tensor([0, 1, 3], device=device)
    metadata.bonus_logits_indices = torch.tensor([2, 4], device=device)
    logits = torch.tensor([[0.0, -float("inf")]] * 5, device=device)
    ids = torch.tensor(candidate_ids, dtype=torch.int64, device=device)
    sampler = object.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler.synthetic_mode = False
    output = sampler.sample_from_topk_candidates(
        metadata, logits, ids, SimpleNamespace(all_random=True, generators={})
    )
    assert output.sampled_token_ids.tolist() == expected


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
def test_v1_spec_presence_uses_refreshed_async_output_and_draft_tokens():
    device = torch.device("cuda")
    metadata = SpecDecodeMetadata.make_dummy([[11, 12], [21]], device)
    metadata.target_logits_indices = torch.tensor([0, 1, 3], device=device)
    metadata.bonus_logits_indices = torch.tensor([2, 4], device=device)
    sampling = SimpleNamespace(
        output_token_ids=[[1], [2]],
        spec_token_ids=[[-1, -1], [-1]],
        presence_penalties=torch.tensor([0.5, -0.75], device=device),
    )

    def refresh_output():
        sampling.output_token_ids[0].append(7)
        sampling.output_token_ids[1].append(8)

    def refresh_draft(draft):
        sampling.spec_token_ids[:] = draft

    batch = SimpleNamespace(
        sampling_metadata=sampling,
        vocab_size=128,
        update_async_output_token_ids=MagicMock(side_effect=refresh_output),
        update_async_spec_token_ids=MagicMock(side_effect=refresh_draft),
    )
    runner = SimpleNamespace(
        input_batch=batch,
        use_async_scheduling=True,
        _draft_token_req_ids=["a", "b"],
        _get_draft_token_ids_cpu=lambda: ([[11, 12], [21]], None),
    )
    penalties, tokens = _presence_inputs(runner, metadata, 5, device)
    assert tokens.tolist() == [
        [1, 7, 128, 128],
        [1, 7, 11, 128],
        [1, 7, 11, 12],
        [2, 8, 128, 128],
        [2, 8, 21, 128],
    ]
    torch.testing.assert_close(
        penalties, torch.tensor([0.5, 0.5, 0.5, -0.75, -0.75], device=device)
    )
    batch.update_async_output_token_ids.assert_called_once()
    batch.update_async_spec_token_ids.assert_called_once()


def _runner_for_greedy():
    metadata = SimpleNamespace(
        all_greedy=True,
        all_random=False,
        generators={},
        max_num_logprobs=None,
        logprob_token_ids=None,
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        no_penalties=True,
        top_k=None,
        top_p=None,
        top_k_max=None,
        thinking_budget_state_holder=None,
        logitsprocs=SimpleNamespace(
            all=[], non_argmax_invariant=[], argmax_invariant=[]
        ),
    )
    batch = SimpleNamespace(
        sampling_metadata=metadata,
        num_reqs=2,
        temperature_cpu=np.array([0.0, 0.0], dtype=np.float32),
    )
    model = SimpleNamespace(get_top_tokens=MagicMock(return_value=torch.tensor([3, 5])))
    return SimpleNamespace(
        model=model,
        input_batch=batch,
        broadcast_pp_output=False,
        sampler=SimpleNamespace(logprobs_mode="raw_logprobs", use_fp64_gumbel=False),
    )


def test_v1_greedy_samples_without_full_logits(monkeypatch):
    monkeypatch.setenv("VLLM_COMPUTE_NANS_IN_LOGITS", "0")
    monkeypatch.setenv("VLLM_RAISE_ON_LOGIT_NANS", "0")
    runner = _runner_for_greedy()
    hidden = torch.zeros((2, 4))
    result = try_sample(
        runner, hidden, SimpleNamespace(has_structured_output_requests=False), None
    )
    assert result.sampled_token_ids.tolist() == [[3], [5]]
    runner.model.get_top_tokens.assert_called_once_with(hidden)


@pytest.mark.parametrize("feature", ["logprobs", "mask", "structured", "nans"])
def test_v1_greedy_keeps_full_logits_when_required(monkeypatch, feature):
    monkeypatch.setenv("VLLM_COMPUTE_NANS_IN_LOGITS", "1" if feature == "nans" else "0")
    monkeypatch.setenv("VLLM_RAISE_ON_LOGIT_NANS", "0")
    runner = _runner_for_greedy()
    scheduler = SimpleNamespace(has_structured_output_requests=feature == "structured")
    if feature == "logprobs":
        runner.input_batch.sampling_metadata.max_num_logprobs = 3
    if feature == "mask":
        runner.input_batch.sampling_metadata.allowed_token_ids_mask = torch.ones((2, 8))
    assert try_sample(runner, torch.zeros((2, 4)), scheduler, None) is None
    runner.model.get_top_tokens.assert_not_called()
