# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.platforms import current_platform

if current_platform.is_rocm():
    pytest.skip(
        reason="FlashInfer GDN prefill is not supported on ROCm.",
        allow_module_level=True,
    )

import flashinfer.gdn_prefill  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vllm.model_executor.layers.mamba.checkpoint import (  # noqa: E402
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _warmup_flashinfer_gdn_prefill,
    fi_chunk_gated_delta_rule,
)  # noqa: E402
from vllm.model_executor.layers.mamba.mamba_utils import (  # noqa: E402
    is_conv_state_dim_first,
)
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (  # noqa: E402
    fused_post_conv_prep,
)
from vllm.v1.attention.backends.gdn_attn import (  # noqa: E402
    GDNFlashInferCheckpointPlan,
    plan_flashinfer_checkpoints,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="SM120 CUDA is required",
)
@pytest.mark.parametrize("use_cp", [False, "auto"])
@torch.inference_mode()
def test_reused_prefill_scratch_preserves_layer_outputs_and_states(use_cp):
    """Later layers may reuse scratch before earlier GPU work has completed."""
    torch.manual_seed(481)
    length, heads, dim = 256, 16, 128
    inputs = []
    for _ in range(3):
        conv = torch.randn(
            (length, 3 * heads * dim), device="cuda", dtype=torch.bfloat16
        )
        a = torch.randn((length, heads), device="cuda", dtype=torch.bfloat16)
        b = torch.randn_like(a)
        log_a = torch.randn(heads, device="cuda", dtype=torch.float32)
        bias = torch.randn_like(log_a)
        inputs.append((conv, a, b, log_a, bias))
    initial = [
        torch.randn((2, heads, dim, dim), device="cuda", dtype=torch.bfloat16) * 0.01
        for _ in inputs
    ]
    cu_seqlens = torch.tensor([0, length], device="cuda", dtype=torch.int64)
    indices = torch.tensor([1], device="cuda", dtype=torch.int32)

    def run(reuse):
        states = [state.clone() for state in initial]
        outputs = []
        buffers = None
        for state, params in zip(states, inputs):
            prepared = fused_post_conv_prep(
                *params,
                heads,
                dim,
                dim,
                apply_l2norm=True,
                output_g_exp=True,
                _output_buffers=buffers if reuse else None,
            )
            if reuse:
                if buffers is None:
                    buffers = prepared
                else:
                    assert all(
                        old.data_ptr() == new.data_ptr()
                        for old, new in zip(buffers, prepared)
                    )
            q, k, v, g, beta = (
                prepared if reuse else (tensor.unsqueeze(0) for tensor in prepared)
            )
            output, _ = fi_chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=False,
                state_indices=indices,
                use_cp=use_cp,
                prepared_inputs=reuse,
            )
            outputs.append(output)
        return outputs, states

    reference_outputs, reference_states = run(False)
    actual_outputs, actual_states = run(True)
    torch.accelerator.synchronize()
    assert all(torch.equal(x, y) for x, y in zip(reference_outputs, actual_outputs))
    assert all(torch.equal(x, y) for x, y in zip(reference_states, actual_states))


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="SM120 CUDA is required",
)
def test_flashinfer_gdn_warmup_covers_serving_compile_keys():
    from flashinfer.gdn_kernels.delta_rule_dsl.custom_compile_cache import (
        _in_mem_compile_cache,
    )

    device = torch.device("cuda")
    heads, dim, chunk = 16, 128, 64
    q = torch.randn((1, chunk, heads, dim), dtype=torch.bfloat16, device=device) * 0.05
    k = torch.randn_like(q) * 0.05
    v = torch.randn_like(q) * 0.05
    g = torch.full((1, chunk, heads), -0.05, dtype=torch.float32, device=device)
    beta = torch.full_like(g, 0.5)
    state = torch.zeros((1, heads, dim, dim), dtype=torch.bfloat16, device=device)
    _warmup_flashinfer_gdn_prefill(
        q,
        k,
        v,
        g,
        beta,
        state,
        checkpoint_buffer_spec=((1, heads, dim, dim), torch.float32),
        use_indexed_prefill_state=True,
    )
    torch.accelerator.synchronize(device)
    warmed_keys = set(_in_mem_compile_cache)
    assert warmed_keys

    for num_seqs, route in ((1, "auto"), (1, False), (16, "auto")):
        total = num_seqs * 128
        q = (
            torch.randn((1, total, heads, dim), dtype=torch.bfloat16, device=device)
            * 0.05
        )
        k = torch.randn_like(q) * 0.05
        v = torch.randn_like(q) * 0.05
        g = torch.full((1, total, heads), 0.95, dtype=torch.float32, device=device)
        beta = torch.full_like(g, 0.5)
        cu = torch.arange(0, total + 1, 128, dtype=torch.int64, device=device)
        checkpoint_cu = torch.arange(
            0, (num_seqs + 1) * 2, 2, dtype=torch.int64, device=device
        )
        for indexed in (False, True):
            for checkpoint in (False, True):
                state = torch.zeros(
                    (num_seqs + int(indexed), heads, dim, dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                indices = (
                    torch.arange(1, num_seqs + 1, dtype=torch.int32, device=device)
                    if indexed
                    else None
                )
                checkpoints = (
                    torch.empty(
                        (num_seqs * 2, heads, dim, dim),
                        dtype=torch.float32,
                        device=device,
                    )
                    if checkpoint
                    else None
                )
                output, _ = fi_chunk_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=state,
                    output_final_state=True,
                    cu_seqlens=cu,
                    use_qk_l2norm_in_kernel=False,
                    use_cp=route,
                    state_indices=indices,
                    state_checkpoints=checkpoints,
                    checkpoint_cu_starts=checkpoint_cu if checkpoint else None,
                    checkpoint_every_n_tokens=64 if checkpoint else 0,
                )
                assert torch.isfinite(output).all()
                assert set(_in_mem_compile_cache) == warmed_keys


def test_flashinfer_gdn_prefill_passes_cu_seqlens_through(monkeypatch):
    """FlashInfer accepts int32 cu_seqlens; the wrapper must not cast them."""
    captured_cu_seqlens = None

    def fake_chunk_gated_delta_rule(**kwargs):
        nonlocal captured_cu_seqlens
        captured_cu_seqlens = kwargs["cu_seqlens"]
        return kwargs["q"]

    monkeypatch.setattr(
        flashinfer.gdn_prefill,
        "chunk_gated_delta_rule",
        fake_chunk_gated_delta_rule,
    )
    q = torch.zeros(1, 2, 1, 2)
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)

    output, final_state = fi_chunk_gated_delta_rule(
        q=q,
        k=q,
        v=q,
        g=torch.zeros(1, 2, 1),
        beta=torch.zeros(1, 2, 1),
        initial_state=torch.zeros(1, 1, 2, 2),
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
    )

    assert captured_cu_seqlens is not None
    assert captured_cu_seqlens is cu_seqlens
    assert output.shape == q.shape
    assert final_state is None


def _mock_indexed_prefill(monkeypatch, device, all_initialized):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    monkeypatch.setattr(
        gdn, "fi_chunk_gated_delta_rule", lambda **kwargs: (kwargs["q"], None)
    )
    q = torch.empty((1, 1, 16, 128), device=device, dtype=torch.bfloat16)
    state = torch.full((2, 16, 128, 128), 5, device=device, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        prefill_has_initial_state=torch.tensor([all_initialized], device=device),
        prefill_state_indices=torch.tensor([1], device=device),
        prefill_all_have_initial_state=all_initialized,
        flashinfer_checkpoint_plan=None,
        num_prefills=1,
        spec_sequence_masks=None,
        prefill_query_start_loc=torch.tensor([0, 1], device=device),
    )
    run = partial(
        gdn.QwenGatedDeltaNetAttention._forward_flashinfer_prefill,
        SimpleNamespace(_use_indexed_prefill_state=True),
        q,
        q,
        q,
        q,
        q,
        metadata,
        ssm_state=state,
        conv_state=q,
        conv_input=None,
        output=None,
    )
    return gdn, q, state, metadata, run


@pytest.mark.parametrize(
    ("all_initialized", "capturing", "zero_calls"),
    [(False, False, 1), (True, False, 0), (True, True, 1)],
)
def test_indexed_prefill_only_skips_proven_initialization(
    monkeypatch, all_initialized, capturing, zero_calls
):
    gdn, q, _, _, run = _mock_indexed_prefill(monkeypatch, "cpu", all_initialized)
    zero = Mock()
    monkeypatch.setattr(gdn, "zero_uninitialized_states", zero)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    result, final = run()
    assert result is q
    assert final is None
    assert zero.call_count == zero_calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_indexed_prefill_capture_retains_dynamic_initialization_mask(monkeypatch):
    gdn, _, state, metadata, run = _mock_indexed_prefill(monkeypatch, "cuda", True)
    # Compile the kernel before capture; its mask must be re-read on replay.
    gdn.zero_uninitialized_states(
        state, metadata.prefill_state_indices, metadata.prefill_has_initial_state
    )
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    metadata.prefill_has_initial_state.fill_(False)
    graph.replay()
    torch.accelerator.synchronize()

    assert torch.count_nonzero(state[1]) == 0
    assert torch.all(state[0] == 5)


@pytest.mark.skipif(
    not (
        current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    ),
    reason="FlashInfer GDN prefill checkpoints need SM90, SM100 or SM120.",
)
@pytest.mark.parametrize("use_cp", [True, False])
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
def test_flashinfer_checkpoints_export_the_state_at_each_offset(use_cp, ssm_dtype):
    """Each exported checkpoint is the state of the prefill stopped there.

    The leading decode row is outside the prefill kernel. The two checkpointed
    prefills put FlashInfer's stride (their offsets' gcd) below both offsets,
    so the exporter must pick each state out of the shared emitted buffer;
    the third prefill takes no checkpoint. Both FlashInfer routes are covered
    because ``use_cp="auto"`` may take either. The conv cache has MTP's spec
    slots after the window, which the conv kernels leave alone.
    """
    torch.manual_seed(0)
    device = "cuda"
    num_qk_heads, num_v_heads, head_dim, conv_dim, state_len = 2, 4, 128, 16, 3
    num_spec = 2
    offsets = [0, 128, 0, 192]
    query_lens = [200, 50, 300]
    state_indices = [NULL_BLOCK_ID, 3, NULL_BLOCK_ID, 5]
    num_blocks = 8

    num_tokens = sum(query_lens)
    q = F.normalize(
        torch.randn(1, num_tokens, num_qk_heads, head_dim, device=device), dim=-1
    ).bfloat16()
    k = F.normalize(
        torch.randn(1, num_tokens, num_qk_heads, head_dim, device=device), dim=-1
    ).bfloat16()
    v = torch.randn(1, num_tokens, num_v_heads, head_dim, device=device).bfloat16()
    g = F.logsigmoid(torch.randn(1, num_tokens, num_v_heads, device=device)).exp()
    beta = torch.sigmoid(torch.randn(1, num_tokens, num_v_heads, device=device))
    initial_state = 0.1 * torch.randn(
        len(query_lens), num_v_heads, head_dim, head_dim, device=device
    )
    prefill_cu = [0]
    for query_len in query_lens:
        prefill_cu.append(prefill_cu[-1] + query_len)

    every_n_tokens, cu_starts, rows = plan_flashinfer_checkpoints(offsets, query_lens)
    state_checkpoints = torch.empty(
        cu_starts[-1], num_v_heads, head_dim, head_dim, device=device
    )
    fi_chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=torch.tensor(prefill_cu, device=device),
        use_qk_l2norm_in_kernel=False,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=torch.tensor(cu_starts, device=device),
        checkpoint_every_n_tokens=every_n_tokens,
        use_cp=use_cp,
    )

    # The exporter sees the decode row's token in front of the prefills.
    raw_qkv = torch.randn(1 + num_tokens, conv_dim * 2, device=device).bfloat16()[
        :, ::2
    ]
    cu_seqlens = torch.tensor([0] + [1 + n for n in prefill_cu], device=device)
    conv_state = torch.zeros(
        num_blocks,
        state_len + num_spec,
        conv_dim,
        device=device,
        dtype=torch.bfloat16,
    ).transpose(-1, -2)
    ssm_state = torch.zeros(
        num_blocks, num_v_heads, head_dim, head_dim, device=device, dtype=ssm_dtype
    )
    MambaPrefillCheckpointExporter(state_len=state_len).export(
        MambaPrefillCheckpointMetadata(
            checkpoint_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
            state_indices=torch.tensor(state_indices, device=device),
        ),
        raw_qkv=raw_qkv,
        conv_state=conv_state,
        recurrent_checkpoint=state_checkpoints,
        recurrent_state=ssm_state,
        cu_seqlens=cu_seqlens,
        recurrent_rows=torch.tensor(rows, device=device),
    )

    conv_shape = (conv_dim, state_len + num_spec)
    spec = MambaSpec(
        block_size=64,
        shapes=(
            conv_shape if is_conv_state_dim_first() else conv_shape[::-1],
            (num_v_heads, head_dim, head_dim),
        ),
        dtypes=(torch.bfloat16, ssm_dtype),
    )
    plan = GDNFlashInferCheckpointPlan.build(
        offsets[1:], query_lens, 1, spec, num_spec, q.device
    )
    plan.states.copy_(state_checkpoints)
    # The next cache group uses the same plan but a different block table.
    for shift in (0, 1):
        pages = [i + shift if i != NULL_BLOCK_ID else i for i in state_indices[1:]]
        actual_conv = torch.zeros_like(conv_state)
        actual_ssm = torch.zeros_like(ssm_state)
        plan.export(
            raw_qkv, actual_conv, actual_ssm, torch.tensor(pages, device=device)
        )
        torch.testing.assert_close(
            actual_conv, conv_state.roll(shift, 0), atol=0, rtol=0
        )
        torch.testing.assert_close(actual_ssm, ssm_state.roll(shift, 0), atol=0, rtol=0)

    written = []
    for row, (offset, block) in enumerate(zip(offsets, state_indices)):
        if not offset:
            continue
        written.append(block)
        seq = row - 1
        start = prefill_cu[seq]
        _, expected_state = fi_chunk_gated_delta_rule(
            q=q[:, start : start + offset],
            k=k[:, start : start + offset],
            v=v[:, start : start + offset],
            g=g[:, start : start + offset],
            beta=beta[:, start : start + offset],
            initial_state=initial_state[seq : seq + 1],
            output_final_state=True,
            cu_seqlens=torch.tensor([0, offset], device=device),
            use_qk_l2norm_in_kernel=False,
        )
        torch.testing.assert_close(
            ssm_state[block].float(), expected_state[0], atol=2e-2, rtol=2e-2
        )
        end = cu_seqlens[row].item() + offset
        torch.testing.assert_close(
            conv_state[block, :, :state_len],
            raw_qkv[end - state_len : end].T,
            atol=0,
            rtol=0,
        )
        assert not conv_state[block, :, state_len:].any()

    untouched = [i for i in range(num_blocks) if i not in written]
    assert not ssm_state[untouched].any()
    assert not conv_state[untouched].any()
