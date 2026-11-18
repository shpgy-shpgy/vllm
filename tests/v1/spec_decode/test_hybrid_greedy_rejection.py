# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("target_token_ids", "expected_tokens", "expected_sampled", "expected_rejected"),
    [
        ([11, 12, 31, 21, 41], [[11, 12, 31], [21, 41, -1]], [3, 2], [0, 0]),
        ([51, 52, 31, 61, 41], [[51, -1, -1], [61, -1, -1]], [1, 1], [2, 1]),
    ],
)
def test_compact_greedy_rejection_sampler(
    target_token_ids: list[int],
    expected_tokens: list[list[int]],
    expected_sampled: list[int],
    expected_rejected: list[int],
) -> None:
    device = torch.device("cuda:0")
    input_batch = SimpleNamespace(
        num_reqs=2,
        num_draft_tokens=3,
        num_draft_tokens_per_req=np.array([2, 1], dtype=np.int32),
        cu_num_logits=torch.tensor([0, 3, 5], dtype=torch.int32, device=device),
        cu_num_logits_np=np.array([0, 3, 5], dtype=np.int32),
        input_ids=torch.tensor([99, 11, 12, 88, 21], dtype=torch.int32, device=device),
        positions=torch.tensor([5, 6, 7, 5, 6], dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.tensor(
            [0, 0, 0, 1, 1], dtype=torch.int32, device=device
        ),
        expanded_local_pos=torch.tensor(
            [0, 1, 2, 0, 1], dtype=torch.int32, device=device
        ),
        logits_indices=torch.arange(5, dtype=torch.int64, device=device),
        seq_lens=torch.tensor([10, 10], dtype=torch.int32, device=device),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    rejection_sampler = RejectionSampler.__new__(RejectionSampler)
    rejection_sampler.num_speculative_steps = 2
    rejection_sampler.synthetic_conditional_rates = None
    rejection_sampler.use_block_verification = False
    rejection_sampler.sampler = SimpleNamespace(
        req_states=SimpleNamespace(
            prefill_len=SimpleNamespace(
                gpu=torch.tensor([1, 1], dtype=torch.int32, device=device)
            )
        )
    )

    output = rejection_sampler.sample_from_greedy_tokens(
        torch.tensor(target_token_ids, dtype=torch.int64, device=device),
        input_batch,
    )
    torch.accelerator.synchronize()

    assert output.sampled_token_ids.tolist() == expected_tokens
    assert output.num_sampled.tolist() == expected_sampled
    assert output.num_rejected.tolist() == expected_rejected
