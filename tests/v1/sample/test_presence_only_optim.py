# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.sample.ops.penalties import apply_all_penalties
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize(
    "histories",
    [
        [[2, 2, 3], [4, -1], []],
        [[], [], []],
    ],
)
def test_presence_only_matches_general_penalties(histories):
    device = torch.device("cuda")
    vocab_size = 8
    logits = torch.randn((3, vocab_size), device=device)
    prompt = torch.tensor([[0, 1], [1, 7], [6, 6]], device=device)
    presence = torch.tensor([0.5, -1.0, 0.0], device=device)
    frequency = torch.zeros(3, device=device)
    repetition = torch.ones(3, device=device)
    expected = apply_all_penalties(
        logits.clone(), prompt, presence, frequency, repetition, histories
    )
    actual = apply_all_penalties(
        logits.clone(),
        None,
        presence,
        frequency,
        repetition,
        histories,
        presence_penalties_only=True,
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
def test_presence_only_sampler_and_rejection_use_current_output_tokens():
    device = torch.device("cuda")
    histories = [[2], [2, 3, 3], [4, -1]]
    repeat_indices = torch.tensor([0, 0, 1], device=device)
    metadata = SimpleNamespace(
        no_penalties=False,
        presence_penalties_only=True,
        prompt_token_ids=None,
        presence_penalties=torch.tensor([0.5, -0.75], device=device),
        frequency_penalties=torch.zeros(2, device=device),
        repetition_penalties=torch.ones(2, device=device),
    )
    logits = torch.zeros((3, 8), device=device)
    actual = RejectionSampler.apply_penalties(
        logits.clone(), metadata, None, repeat_indices, histories
    )
    metadata.presence_penalties_only = False
    metadata.prompt_token_ids = torch.tensor([[0, 1], [6, 7]], device=device)
    expected = RejectionSampler.apply_penalties(
        logits.clone(), metadata, None, repeat_indices, histories
    )
    torch.testing.assert_close(actual, expected)
    assert actual[1, 3] == -0.5
    assert actual[2, 4] == 0.75
    metadata.presence_penalties_only = True
    metadata.prompt_token_ids = None
    single = Sampler.apply_penalties(logits[:2].clone(), metadata, histories[:2])
    assert single[0, 2] == -0.5
    assert single[1, 3] == 0.75
