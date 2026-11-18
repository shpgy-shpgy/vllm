# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")


@pytest.mark.parametrize(
    "candidates,expected,sampled,rejected",
    [
        (
            [[11, 101], [12, 102], [31, 103], [21, 104], [41, 105]],
            [[11, 12, 31], [21, 41, -1]],
            [3, 2],
            [0, 0],
        ),
        (
            [[51, 101], [52, 102], [31, 103], [61, 104], [41, 105]],
            [[51, -1, -1], [61, -1, -1]],
            [1, 1],
            [2, 1],
        ),
    ],
)
@torch.inference_mode()
def test_compact_speculative_sampling(candidates, expected, sampled, rejected):
    device = torch.device("cuda")
    batch = SimpleNamespace(
        num_reqs=2,
        num_draft_tokens=3,
        num_draft_tokens_per_req=np.array([2, 1], dtype=np.int32),
        cu_num_logits=torch.tensor([0, 3, 5], dtype=torch.int32, device=device),
        cu_num_logits_np=np.array([0, 3, 5], dtype=np.int32),
        input_ids=torch.tensor([99, 11, 12, 88, 21], dtype=torch.int32, device=device),
        positions=torch.tensor([4, 5, 6, 4, 5], dtype=torch.int64, device=device),
        logits_indices=torch.arange(5, dtype=torch.int64, device=device),
        expanded_idx_mapping=torch.tensor(
            [0, 0, 0, 1, 1], dtype=torch.int32, device=device
        ),
        expanded_local_pos=torch.tensor(
            [0, 1, 2, 0, 1], dtype=torch.int32, device=device
        ),
        seq_lens=torch.tensor([10, 10], dtype=torch.int32, device=device),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    logits = torch.tensor([[0.0, -float("inf")]] * 5, device=device)
    sampler = RejectionSampler.__new__(RejectionSampler)
    sampler.num_speculative_steps = 2
    sampler.synthetic_conditional_rates = None
    sampler.use_block_verification = False
    sampler.sampler = SimpleNamespace(
        req_states=SimpleNamespace(
            prefill_len=SimpleNamespace(
                gpu=torch.tensor([1, 1], dtype=torch.int32, device=device)
            )
        )
    )
    output = sampler.sample_from_topk_candidates(
        logits, torch.tensor(candidates, dtype=torch.int64, device=device), batch
    )
    assert output.sampled_token_ids.tolist() == expected
    assert output.num_sampled.tolist() == sampled
    assert output.num_rejected.tolist() == rejected
