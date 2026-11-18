# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical check of the original mixed FA2 split boundary."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="requires SM120",
)


@torch.inference_mode()
def test_mixed_fa2_split_matches_single_call(monkeypatch):
    from vllm.mach.fp8 import attention
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionImpl,
        FlashAttentionMetadata,
    )

    torch.manual_seed(31)
    device = "cuda"
    lengths = [1, 1, 5, 7]
    starts = torch.tensor([0, 1, 2, 7, 14], dtype=torch.int32, device=device)
    query = torch.randn((sum(lengths), 16, 256), device=device, dtype=torch.bfloat16)
    cache = torch.randn((4, 4, 528, 512), device=device, dtype=torch.bfloat16)
    metadata = FlashAttentionMetadata(
        num_actual_tokens=sum(lengths),
        max_query_len=max(lengths),
        query_start_loc=starts,
        max_seq_len=24,
        seq_lens=torch.tensor([12, 13, 17, 24], dtype=torch.int32, device=device),
        block_table=torch.arange(4, dtype=torch.int32, device=device).view(4, 1),
        slot_mapping=torch.zeros(sum(lengths), dtype=torch.int64, device=device),
        num_split_decodes=2,
        prefill_query_start_loc=torch.tensor(
            [0, 5, 12], dtype=torch.int32, device=device
        ),
    )
    impl = SimpleNamespace(
        vllm_flash_attn_version=2,
        attn_type=AttentionType.DECODER,
        head_size=256,
        num_heads=16,
        num_kv_heads=4,
        supports_quant_query_input=False,
        kv_cache_dtype="auto",
        dcp_world_size=1,
        scale=256**-0.5,
        sliding_window=None,
        logits_soft_cap=0,
        alibi_slopes=None,
        sinks=None,
        fa4_hd256=False,
    )
    layer = SimpleNamespace(
        _q_scale=torch.tensor(1.0, device=device),
        _k_scale=torch.tensor(1.0, device=device),
        _v_scale=torch.tensor(1.0, device=device),
    )
    predicate = attention.mixed_fa2_eligible
    hits = []

    def record(*args):
        result = predicate(*args)
        hits.append(result)
        return result

    monkeypatch.setattr(attention, "mixed_fa2_eligible", record)
    split = torch.empty_like(query)
    FlashAttentionImpl.forward(
        impl, layer, query, query[:, :4], query[:, :4], cache, metadata, split
    )
    assert hits == [True]
    metadata.num_split_decodes = 0
    reference = torch.empty_like(query)
    FlashAttentionImpl.forward(
        impl, layer, query, query[:, :4], query[:, :4], cache, metadata, reference
    )
    torch.testing.assert_close(split, reference, rtol=0.02, atol=0.02)
