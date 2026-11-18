# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantized lm-head candidate search for the V1 and V2 GPU samplers."""

from __future__ import annotations

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


@torch.inference_mode()
def prepare(runner, config, *, reload: bool = False) -> int:
    """Prepare an auxiliary quantized copy after model loading.

    Returns its persistent bytes for the worker's memory accounting.
    """
    from vllm.config import CUDAGraphMode
    from vllm.model_executor.layers.hybrid_nvfp4_lm_head import (
        autotune_hybrid_nvfp4_lm_head,
        get_hybrid_nvfp4_lm_head,
        prepare_hybrid_nvfp4_lm_head,
        release_hybrid_nvfp4_lm_head,
        warmup_hybrid_nvfp4_lm_head_kernels,
    )
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.platforms import current_platform

    if envs.VLLM_HYBRID_NVFP4_LM_HEAD:
        kind = "NVFP4"
        candidates = envs.VLLM_HYBRID_NVFP4_LM_HEAD_CANDIDATES
        prepare_head = prepare_hybrid_nvfp4_lm_head
        get_head = get_hybrid_nvfp4_lm_head
        release_head = release_hybrid_nvfp4_lm_head
        warmup_head = warmup_hybrid_nvfp4_lm_head_kernels
        autotune_head = autotune_hybrid_nvfp4_lm_head
        use_flashinfer_topk = envs.VLLM_HYBRID_NVFP4_LM_HEAD_USE_FLASHINFER_TOPK
    elif envs.VLLM_HYBRID_MXFP4_LM_HEAD:
        from vllm.model_executor.layers.hybrid_mxfp4_lm_head import (
            autotune_hybrid_mxfp4_lm_head,
            get_hybrid_mxfp4_lm_head,
            prepare_hybrid_mxfp4_lm_head,
            release_hybrid_mxfp4_lm_head,
            warmup_hybrid_mxfp4_lm_head_kernels,
        )

        kind = "MXFP4"
        candidates = envs.VLLM_HYBRID_MXFP4_LM_HEAD_CANDIDATES
        prepare_head = prepare_hybrid_mxfp4_lm_head
        get_head = get_hybrid_mxfp4_lm_head
        release_head = release_hybrid_mxfp4_lm_head
        warmup_head = warmup_hybrid_mxfp4_lm_head_kernels
        autotune_head = autotune_hybrid_mxfp4_lm_head
        use_flashinfer_topk = envs.VLLM_HYBRID_MXFP4_LM_HEAD_USE_FLASHINFER_TOPK
    elif envs.VLLM_HYBRID_MXFP8_LM_HEAD:
        from vllm.model_executor.layers.hybrid_mxfp8_lm_head import (
            autotune_hybrid_mxfp8_lm_head,
            get_hybrid_mxfp8_lm_head,
            prepare_hybrid_mxfp8_lm_head,
            release_hybrid_mxfp8_lm_head,
            warmup_hybrid_mxfp8_lm_head_kernels,
        )

        kind = "MXFP8"
        candidates = envs.VLLM_HYBRID_MXFP8_LM_HEAD_CANDIDATES
        prepare_head = prepare_hybrid_mxfp8_lm_head
        get_head = get_hybrid_mxfp8_lm_head
        release_head = release_hybrid_mxfp8_lm_head
        warmup_head = warmup_hybrid_mxfp8_lm_head_kernels
        autotune_head = autotune_hybrid_mxfp8_lm_head
        use_flashinfer_topk = envs.VLLM_HYBRID_MXFP8_LM_HEAD_USE_FLASHINFER_TOPK
    else:
        return 0

    if not current_platform.is_cuda() or not current_platform.has_device_capability(
        120 if kind == "NVFP4" else 100
    ):
        return 0
    loaded_model = runner.get_model()
    model = getattr(loaded_model, "language_model", loaded_model)
    head = getattr(model, "lm_head", None)
    if head is None:
        head = getattr(getattr(model, "model", None), "embed_tokens", None)
    processor = getattr(model, "logits_processor", None)
    if head is None or processor is None or not hasattr(head, "shard_indices"):
        return 0
    weight = getattr(head, "weight", None)
    shard = head.shard_indices
    if (
        weight is None
        or not isinstance(
            head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        )
        or shard.num_added_elements_padded != 0
        or processor.logits_as_input
    ):
        return 0
    if reload:
        release_head(head)
        runner._hybrid_nvfp4_context = None
    if not prepare_head(head, candidates=candidates):
        return 0
    state = get_head(head)
    assert state is not None
    tp_size = head.tp_size
    from vllm.model_executor.layers.hybrid_mxfp8_lm_head import autotune_row_buckets

    row_shapes = sorted(
        {
            size
            for size in config.compilation_config.cudagraph_capture_sizes or []
            if isinstance(size, int)
            and size > 0
            and (state.max_rows <= 0 or size <= state.max_rows)
        }
    )
    if not row_shapes:
        row_shapes = list(autotune_row_buckets(state.max_rows or 2048))
    if row_shapes[0] != 1:
        row_shapes.insert(0, 1)
    elapsed, tuned_shapes = autotune_head(state, weight, tuple(row_shapes))
    logger.info(
        "Warmed hybrid %s lm-head for %d row shapes in %.2fs",
        kind,
        len(tuned_shapes),
        elapsed,
    )
    warmup_head(state, weight, tp_size)
    graph_bytes = 0
    if (
        kind == "NVFP4"
        and envs.VLLM_HYBRID_NVFP4_LM_HEAD_CUDAGRAPH
        and config.use_v2_model_runner
        and not config.model_config.enforce_eager
        and not config.model_config.enable_sleep_mode
        and config.speculative_config is None
        and config.lora_config is None
        and not config.offload_config.uva.cpu_offload_gb
        and not config.offload_config.prefetch.offload_group_size
        and config.compilation_config.cudagraph_mode is not None
        and config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
    ):
        allocated_before = torch.cuda.memory_allocated(weight.device)
        state.capture_head_graphs(weight, config.scheduler_config.max_num_seqs)
        graph_bytes = max(
            0, torch.cuda.memory_allocated(weight.device) - allocated_before
        )
    runner._hybrid_nvfp4_context = (head, processor, state)
    runner._hybrid_head_kind = kind
    # All TP ranks must agree on admission before their collectives. The last
    # vocab shard can contain fewer real tokens than the other padded shards.
    per_rank_org = head.org_vocab_size_padded // tp_size
    runner._hybrid_nvfp4_min_active_vocab = max(
        0, head.org_vocab_size - (tp_size - 1) * per_rank_org
    )
    logger.info_once(
        "Enabled hybrid %s lm-head: candidates=%d, FlashInfer top-k=%s",
        kind,
        candidates,
        use_flashinfer_topk,
    )
    if reload:
        return 0
    return (
        state.weight.nbytes
        + state.scale.nbytes
        + getattr(getattr(state, "global_scale", None), "nbytes", 0)
        + graph_bytes
    )


@torch.inference_mode()
def prepare_draft(runner, config, *, reload: bool = False) -> int:
    """Prepare distinct draft heads and retain their processor controls."""
    draft = getattr(getattr(runner, "speculator", None), "model", None)
    if not isinstance(draft, torch.nn.Module):
        return 0
    from vllm.model_executor.layers.hybrid_mxfp4_lm_head import (
        release_hybrid_mxfp4_lm_head,
    )
    from vllm.model_executor.layers.hybrid_mxfp8_lm_head import (
        release_hybrid_mxfp8_lm_head,
    )
    from vllm.model_executor.layers.hybrid_nvfp4_lm_head import (
        release_hybrid_nvfp4_lm_head,
    )

    if envs.VLLM_HYBRID_NVFP4_LM_HEAD:
        release = release_hybrid_nvfp4_lm_head
    elif envs.VLLM_HYBRID_MXFP4_LM_HEAD:
        release = release_hybrid_mxfp4_lm_head
    else:
        release = release_hybrid_mxfp8_lm_head

    class DraftRunner:
        batch_sharder = None

        def __init__(self, model):
            self.model = model

        def get_model(self):
            return self.model

    target_context = getattr(runner, "_hybrid_nvfp4_context", None)
    target_head = target_context[0] if target_context else None
    seen_heads = set()
    processors = {}
    allocated_before = torch.cuda.memory_allocated()
    for module in draft.modules():
        processor = getattr(module, "logits_processor", None)
        head = getattr(module, "lm_head", None)
        if processor is None or head is None:
            continue
        processors[id(processor)] = processor
        if head is target_head or id(head) in seen_heads:
            continue
        seen_heads.add(id(head))
        if reload:
            release(head)
        prepare(DraftRunner(module), config)
    runner._hybrid_draft_processors = tuple(processors.values())
    return max(0, torch.cuda.memory_allocated() - allocated_before)


def _stochastic_eligible(sampler, indices) -> bool:
    """Keep requests with logit processors on the full-vocabulary path."""
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

    processors = sampler.logits_processors
    if (
        len(processors) != 3
        or tuple(type(p) for p in processors)
        != (LogitBiasState, PenaltiesState, BadWordsState)
        or processors[1] is not sampler.penalties_state
        or np.any(processors[0].use_logit_bias[indices])
        or np.any(processors[1].repetition_penalty.np[indices] != 1)
        or np.any(processors[1].frequency_penalty.np[indices] != 0)
        or np.any(processors[2].num_bad_words.np[indices] != 0)
    ):
        return False
    thinking = sampler.thinking_budget_state
    if thinking.enabled and np.any(thinking.use_thinking_budget[indices]):
        return False
    states = sampler.sampling_states
    temp, top_k, top_p = (
        states.temperature.np[indices],
        states.top_k.np[indices],
        states.top_p.np[indices],
    )
    return bool(
        np.all(np.isfinite(temp))
        and np.all(temp > 0)
        and np.all((top_k > 0) & (top_k <= 64) & (top_k < states.vocab_size))
        and np.all((top_p > 0) & (top_p <= 1))
        and np.all(states.min_p.np[indices] == 0)
    )


@torch.inference_mode()
def try_logits_v1(runner, hidden, scheduler_output, spec_decode_metadata):
    """Build compact logits for V1's normal sampler when it can use top-k."""
    from vllm.distributed import tensor_model_parallel_all_gather

    context = getattr(runner, "_hybrid_nvfp4_context", None)
    batch = runner.input_batch
    metadata = batch.sampling_metadata
    if (
        context is None
        or runner.broadcast_pp_output
        or spec_decode_metadata is not None
        or scheduler_output.has_structured_output_requests
        or batch.num_reqs == 0
        or hidden.shape[0] != batch.num_reqs
        or metadata.max_num_logprobs is not None
        or metadata.logprob_token_ids
        or metadata.allowed_token_ids_mask is not None
        or metadata.bad_words_token_ids
    ):
        return None
    presence_only = not metadata.no_penalties
    if presence_only and (
        metadata.all_greedy
        or np.any(batch.repetition_penalties_cpu[: batch.num_reqs] != 1)
        or np.any(batch.frequency_penalties_cpu[: batch.num_reqs] != 0)
    ):
        return None
    holder = metadata.thinking_budget_state_holder
    if holder is not None and holder.has_tracked_requests():
        return None
    processors = (
        metadata.logitsprocs.non_argmax_invariant
        if metadata.all_greedy
        else metadata.logitsprocs.all
    )
    for processor in processors:
        if any(
            getattr(processor, name, None)
            for name in ("biases", "min_toks", "min_p_count")
        ):
            return None
        if not any(
            hasattr(processor, name) for name in ("biases", "min_toks", "min_p_count")
        ):
            return None
    if metadata.all_greedy:
        top_k = 1
    elif metadata.all_random:
        top_ks = batch.top_k_cpu[: batch.num_reqs]
        if not np.all((top_ks > 0) & (top_ks <= 64)):
            return None
        top_k = int(np.max(top_ks))
    else:
        return None

    head, processor, state = context
    kind = getattr(runner, "_hybrid_head_kind", "NVFP4")
    if processor.scale <= 0:
        return None
    hidden = hidden.contiguous()
    shard = head.shard_indices
    active = shard.org_vocab_end_index - shard.org_vocab_start_index
    if not state.can_use(
        hidden,
        bf16_weight=head.weight,
        active_vocab_size=runner._hybrid_nvfp4_min_active_vocab,
        top_k=top_k,
    ):
        return None
    bias = getattr(head, "bias", None)
    coarse = state.coarse_logits(hidden, bias)
    if presence_only:
        batch.update_async_output_token_ids()
        row_indices = []
        token_indices = []
        for row, token_ids in enumerate(metadata.output_token_ids):
            local_ids = {
                token - shard.org_vocab_start_index
                for token in token_ids
                if shard.org_vocab_start_index <= token < shard.org_vocab_end_index
            }
            row_indices.extend([row] * len(local_ids))
            token_indices.extend(local_ids)
        coarse = coarse.float()
        if processor.soft_cap is not None:
            coarse = torch.tanh(coarse / processor.soft_cap) * processor.soft_cap
        coarse *= processor.scale
        if token_indices:
            rows = torch.tensor(row_indices, dtype=torch.long, device=hidden.device)
            tokens = torch.tensor(token_indices, dtype=torch.long, device=hidden.device)
            coarse[rows, tokens] -= metadata.presence_penalties[rows]
        logger.info_once("Using V1 hybrid %s lm-head with presence penalties", kind)
    if active < coarse.shape[-1]:
        coarse[:, active:] = -float("inf")
    selected = state.select_candidates(coarse, top_k=top_k)
    refined = state.refine_logits(hidden, head.weight, selected, bias)
    if processor.soft_cap is not None or processor.scale != 1:
        refined = refined.float()
        if processor.soft_cap is not None:
            refined = torch.tanh(refined / processor.soft_cap) * processor.soft_cap
        refined *= processor.scale
    selected = selected.to(torch.int64) + shard.org_vocab_start_index
    if runner.parallel_config.tensor_parallel_size > 1:
        selected = tensor_model_parallel_all_gather(selected, dim=-1)
        refined = tensor_model_parallel_all_gather(refined, dim=-1)
    logits = torch.full(
        (hidden.shape[0], processor.org_vocab_size),
        -float("inf"),
        dtype=refined.dtype,
        device=refined.device,
    )
    logits.scatter_(1, selected, refined)
    logger.info_once("Using hybrid %s lm-head with the V1 sampler", kind)
    return logits


@torch.inference_mode()
def try_sample(runner, hidden_states, batch, grammar_output):
    """Use compact sampling where the original sampler permits it."""
    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.argmax_triton import (
        indexed_argmax_triton,
        reduce_global_argmax_triton,
    )
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    context = getattr(runner, "_hybrid_nvfp4_context", None)
    sampler = runner.sampler
    if (
        context is None
        or sampler is None
        or grammar_output is not None
        or getattr(batch, "has_structured_output_reqs", False)
        or batch.num_reqs == 0
        or sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
    ):
        return None
    indices = batch.idx_mapping_np
    if sampler.get_logprobs_dims(indices) is not None:
        return None
    temperatures = sampler.sampling_states.temperature.np[indices]
    greedy = bool(np.all(temperatures == 0))
    if greedy:
        if np.any(sampler.needs_logits_processing[indices]):
            return None
        top_k = 1
    else:
        if not _stochastic_eligible(sampler, indices):
            return None
        top_k = int(np.max(sampler.sampling_states.top_k.np[indices]))

    speculative = batch.num_draft_tokens != 0
    if speculative:
        rejection = runner.rejection_sampler
        speculator = runner.speculator
        if (
            rejection is None
            or speculator is None
            or speculator.draft_logits is not None
            or rejection.synthetic_conditional_rates is not None
            or rejection.use_block_verification
            or rejection.fly_window_size
            or rejection.watermark_key is not None
            or (
                not greedy
                and np.any(sampler.penalties_state.presence_penalty.np[indices] != 0)
            )
        ):
            return None

    head, processor, state = context
    kind = getattr(runner, "_hybrid_head_kind", "NVFP4")
    if greedy and (processor.scale <= 0 or processor.soft_cap is not None):
        return None
    hidden = hidden_states[batch.logits_indices].contiguous()
    all_rows = hidden.shape[0]
    decode_rows = prefill_rows = None
    if (
        kind in ("NVFP4", "MXFP4")
        and envs.VLLM_HYBRID_MXFP4_LM_HEAD_MIXED_BATCH_MODE
        in ("row_split", "draft_all")
        and np.any(batch.is_prefilling_np)
    ):
        decode_mask = np.repeat(
            ~batch.is_prefilling_np, np.diff(batch.cu_num_logits_np)
        )
        if not np.any(decode_mask):
            return None
        if not np.all(decode_mask):
            decode_rows = torch.from_numpy(np.flatnonzero(decode_mask)).to(
                hidden.device
            )
            prefill_rows = torch.from_numpy(np.flatnonzero(~decode_mask)).to(
                hidden.device
            )
            prefill_hidden = hidden.index_select(0, prefill_rows)
            hidden = hidden.index_select(0, decode_rows)
    shard = head.shard_indices
    bias = getattr(head, "bias", None)
    has_presence = not greedy and bool(
        np.any(sampler.penalties_state.presence_penalty.np[indices] != 0)
    )
    active = shard.org_vocab_end_index - shard.org_vocab_start_index
    if not state.can_use(
        hidden,
        bf16_weight=head.weight,
        active_vocab_size=runner._hybrid_nvfp4_min_active_vocab,
        top_k=top_k,
    ):
        return None
    prefill_logits = None
    if prefill_rows is not None:
        if runner.parallel_config.tensor_parallel_size > 1:
            prefill_logits = processor(head, prefill_hidden, bias, skip_gather=True)
            prefill_logits = tensor_model_parallel_all_gather(prefill_logits, dim=-1)
            prefill_logits = prefill_logits[:, : processor.org_vocab_size]
        else:
            prefill_logits = runner.model.compute_logits(prefill_hidden)
        logger.info_once("Using hybrid %s lm-head for mixed decode rows", kind)
    graph_eligible = (
        bias is None
        and not has_presence
        and processor.scale > 0
        and active == state.output_size
    )
    replay_greedy = getattr(state, "replay_greedy", None)
    replay_candidates = getattr(state, "replay_candidates", None)
    token_ids = (
        replay_greedy(hidden, head.weight)
        if greedy
        and graph_eligible
        and replay_greedy is not None
        and runner.parallel_config.tensor_parallel_size == 1
        else None
    )
    candidates = (
        replay_candidates(hidden, head.weight, top_k)
        if token_ids is None and graph_eligible and replay_candidates is not None
        else None
    )
    if token_ids is None and candidates is None:
        coarse = state.coarse_logits(hidden, bias)
        if processor.scale <= 0 or has_presence:
            coarse = coarse.float()
            if processor.soft_cap is not None:
                coarse = torch.tanh(coarse / processor.soft_cap) * processor.soft_cap
            coarse *= processor.scale
        if has_presence:
            penalties = sampler.penalties_state
            from vllm.model_executor.layers.presence_penalty_triton import (
                apply_presence_penalty_from_counts,
                apply_sparse_presence_penalty,
            )

            request_indices = batch.idx_mapping
            amounts = penalties.presence_penalty.gpu[request_indices]
            if decode_rows is not None:
                request_indices = request_indices.index_select(0, decode_rows)
                amounts = amounts.index_select(0, decode_rows)
            shard_args = dict(
                org_vocab_start=shard.org_vocab_start_index,
                num_org_elements=shard.num_org_elements,
                num_org_elements_padded=shard.num_org_elements_padded,
                added_vocab_start=shard.added_vocab_start_index,
                num_added_elements=shard.num_added_elements,
            )
            if penalties.output_unique_token_ids is not None:
                apply_sparse_presence_penalty(
                    coarse,
                    penalties.output_unique_token_ids,
                    penalties.num_output_unique_tokens,
                    request_indices,
                    amounts,
                    **shard_args,
                )
            else:
                apply_presence_penalty_from_counts(
                    coarse,
                    penalties.output_bin_counts,
                    request_indices,
                    amounts,
                    **shard_args,
                )
            logger.info_once("Using hybrid %s lm-head with presence penalties", kind)
        if active < coarse.shape[-1]:
            coarse[:, active:] = -float("inf")
        selected = state.select_candidates(coarse, top_k=top_k)
        refined = state.refine_logits(hidden, head.weight, selected, bias)
    elif candidates is not None:
        refined, selected = candidates
        coarse = None
        logger.info_once("Replaying the hybrid NVFP4 lm-head candidate CUDA graph")
    else:
        logger.info_once("Replaying the hybrid NVFP4 lm-head greedy CUDA graph")
    logger.info_once(
        "Using hybrid %s lm-head for %s sampling", kind, "greedy" if greedy else "top-k"
    )
    if not greedy:
        # Use vLLM's original sampler and RNG on a sparse full-vocabulary view.
        if processor.soft_cap is not None or processor.scale != 1:
            refined = refined.float()
            if processor.soft_cap is not None:
                refined = torch.tanh(refined / processor.soft_cap) * processor.soft_cap
            refined *= processor.scale
        selected = selected.to(torch.int64) + shard.org_vocab_start_index
        if runner.parallel_config.tensor_parallel_size > 1:
            selected = tensor_model_parallel_all_gather(selected, dim=-1)
            refined = tensor_model_parallel_all_gather(refined, dim=-1)
        logits = torch.full(
            (hidden.shape[0], processor.org_vocab_size),
            -float("inf"),
            dtype=refined.dtype,
            device=refined.device,
        )
        logits.scatter_(1, selected, refined)
        if prefill_rows is not None:
            assert prefill_logits is not None and decode_rows is not None
            mixed_dtype = torch.promote_types(logits.dtype, prefill_logits.dtype)
            mixed_logits = torch.empty(
                (all_rows, logits.shape[-1]), device=logits.device, dtype=mixed_dtype
            )
            mixed_logits.index_copy_(0, decode_rows, logits.to(mixed_dtype))
            mixed_logits.index_copy_(0, prefill_rows, prefill_logits.to(mixed_dtype))
            logits = mixed_logits
        if speculative:
            logger.info_once(
                "Using hybrid %s lm-head for top-k speculative decoding", kind
            )
            output = runner.rejection_sampler(logits, batch, speculator.draft_logits)
        else:
            output = sampler(logits, batch)
    else:
        tp = runner.parallel_config.tensor_parallel_size
        if token_ids is None:
            if refined.shape[-1] <= 1024:
                local_values, token_ids = indexed_argmax_triton(
                    refined, selected, index_offset=shard.org_vocab_start_index
                )
            else:
                local_values = refined.float().max(dim=-1).values
                token_ids = (
                    torch.where(
                        refined == local_values[:, None],
                        selected.to(torch.int64) + shard.org_vocab_start_index,
                        torch.iinfo(torch.int64).max,
                    )
                    .min(dim=-1)
                    .values
                )
            if tp > 1:
                pairs = torch.stack((local_values, token_ids.float()), dim=-1)
                token_ids = reduce_global_argmax_triton(
                    tensor_model_parallel_all_gather(pairs, dim=-1), tp_size=tp
                )
        if prefill_rows is not None:
            assert prefill_logits is not None and decode_rows is not None
            mixed_tokens = token_ids.new_empty(all_rows)
            mixed_tokens.index_copy_(0, decode_rows, token_ids)
            mixed_tokens.index_copy_(
                0, prefill_rows, prefill_logits.argmax(dim=-1).to(token_ids.dtype)
            )
            token_ids = mixed_tokens
        if speculative:
            logger.info_once(
                "Using hybrid %s lm-head for greedy speculative decoding", kind
            )
            output = runner.rejection_sampler.sample_from_greedy_tokens(
                token_ids.to(torch.int64), batch
            )
        else:
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                batch.seq_lens.new_ones(batch.num_reqs),
                batch.seq_lens,
                batch.cu_num_logits,
                batch.idx_mapping,
                sampler.req_states.prefill_len.gpu,
            )
            output = SamplerOutput(
                sampled_token_ids=token_ids.to(torch.int64).view(-1, 1),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )
    return output, output.num_sampled, output.num_rejected
