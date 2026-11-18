# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-shard sampling against dense reference logits."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="compact vocab sampling requires CUDA"
)


def make_head(vocab: int, dim: int):
    weight = torch.randn((vocab, dim), dtype=torch.bfloat16, device="cuda")
    shard = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=vocab,
        num_org_vocab_padding=0,
        num_org_elements=vocab,
        num_org_elements_padded=vocab,
        num_elements_padded=vocab,
        added_vocab_start_index=vocab,
        num_added_elements=0,
        num_added_elements_padded=0,
    )
    quant_method = SimpleNamespace(
        apply=lambda layer, x, bias=None: F.linear(x, weight, bias)
    )
    return SimpleNamespace(
        weight=weight,
        shard_indices=shard,
        tp_size=1,
        org_vocab_size=vocab,
        org_vocab_size_padded=vocab,
        quant_method=quant_method,
    )


@torch.inference_mode()
def test_vocab_topk_candidates_match_dense_with_presence_penalty():
    torch.manual_seed(51)
    batch, vocab, dim = 4, 1024, 128
    head = make_head(vocab, dim)
    hidden = torch.randn((batch, dim), dtype=torch.bfloat16, device="cuda")
    counts = torch.zeros((batch, vocab), dtype=torch.int32, device="cuda")
    counts[:, :20] = 1
    penalties = torch.full((batch,), 0.3, dtype=torch.float32, device="cuda")
    indices = torch.arange(batch, dtype=torch.int32, device="cuda")
    with set_current_vllm_config(VllmConfig()):
        processor = LogitsProcessor(vocab)
    values, ids = processor.get_topk_candidates(
        head,
        hidden,
        top_k=32,
        top_p=1.0,
        temperature=0.8,
        presence_penalties=penalties,
        output_token_counts=counts,
        presence_request_indices=indices,
    )
    dense = F.linear(hidden, head.weight).float()
    dense[:, :20] -= 0.3
    dense /= 0.8
    expected_values, expected_ids = dense.topk(32)
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    sampled = processor.sample_topk_tokens(
        head, hidden, top_k=32, top_p=1.0, temperature=0.8
    )
    unpenalized = F.linear(hidden, head.weight).float()
    assert (unpenalized >= unpenalized.gather(1, sampled[:, None])).sum(-1).le(32).all()


@torch.inference_mode()
def test_vocab_full_sampling_respects_active_vocab():
    torch.manual_seed(61)
    batch, vocab, dim = 8, 1024, 128
    head = make_head(vocab, dim)
    head.shard_indices.num_org_vocab_padding = 16
    head.shard_indices.num_org_elements = vocab - 16
    hidden = torch.randn((batch, dim), dtype=torch.bfloat16, device="cuda")
    with set_current_vllm_config(VllmConfig()):
        processor = LogitsProcessor(vocab - 16)
    sampled = processor.sample_full_tokens(head, hidden, temperature=0.9)
    assert sampled.shape == (batch,)
    assert torch.all((sampled >= 0) & (sampled < vocab - 16))


@torch.inference_mode()
def test_padded_tp_shards_return_equal_candidate_widths():
    torch.manual_seed(71)
    hidden = torch.randn((2, 32), dtype=torch.bfloat16, device="cuda")
    full = make_head(16, 32)
    padded = make_head(16, 32)
    for head in (full, padded):
        head.tp_size = 2
    padded.shard_indices.org_vocab_start_index = 16
    padded.shard_indices.org_vocab_end_index = 19
    padded.shard_indices.num_org_elements = 3
    padded.shard_indices.num_org_vocab_padding = 13
    with set_current_vllm_config(VllmConfig()):
        processor = LogitsProcessor(19)
    full_vals, _, _, _ = processor._get_local_topk(
        full, hidden, top_k=8, temperature=1.0
    )
    padded_vals, _, _, _ = processor._get_local_topk(
        padded, hidden, top_k=8, temperature=1.0
    )
    assert full_vals.shape == padded_vals.shape == (2, 8)
    assert torch.isfinite(padded_vals).sum(dim=1).tolist() == [3, 3]
