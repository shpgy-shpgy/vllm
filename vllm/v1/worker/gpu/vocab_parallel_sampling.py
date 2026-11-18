# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-parallel sampling without gathering full-vocabulary logits."""

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def try_sample(runner, hidden_states, batch, grammar_output):
    sampler = runner.sampler
    if (
        sampler is None
        or not hasattr(sampler, "get_vocab_parallel_sampling_params")
        or batch.num_reqs == 0
        or envs.VLLM_MACH_MXFP8_GREEDY_HEAD
        or grammar_output is not None
        or getattr(batch, "has_structured_output_reqs", False)
        or runner.model_state.num_new_sampled_tokens_per_step != 1
    ):
        return None
    if (
        getattr(runner, "_hybrid_nvfp4_context", None) is not None
        and (envs.VLLM_HYBRID_NVFP4_LM_HEAD or envs.VLLM_HYBRID_MXFP4_LM_HEAD)
        and envs.VLLM_HYBRID_MXFP4_LM_HEAD_MIXED_BATCH_MODE
        in ("row_split", "draft_all")
        and np.any(batch.is_prefilling_np)
    ):
        # The hybrid adapter preserves the requested per-row prefill split.
        return None
    params = sampler.get_vocab_parallel_sampling_params(batch)
    if params is None:
        return None

    mode, top_k, top_p, temperature, presence_only = params
    hidden = hidden_states[batch.logits_indices]
    sampled = None
    if batch.num_draft_tokens == 0:
        if mode == "greedy" and hasattr(runner.model, "get_top_tokens"):
            sampled = runner.model.get_top_tokens(hidden)
        elif mode == "full" and hasattr(runner.model, "sample_full_tokens"):
            sampled = runner.model.sample_full_tokens(hidden, temperature=temperature)
        elif mode == "topk" and hasattr(runner.model, "sample_topk_tokens"):
            if presence_only:
                (
                    penalties,
                    counts,
                    request_indices,
                    unique_ids,
                    num_unique,
                ) = sampler.get_vocab_parallel_presence_inputs(batch)
            else:
                penalties = counts = request_indices = unique_ids = num_unique = None
            sampled = runner.model.sample_topk_tokens(
                hidden,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                presence_penalties=penalties,
                output_token_counts=counts,
                presence_request_indices=request_indices,
                output_unique_token_ids=unique_ids,
                num_output_unique_tokens=num_unique,
            )
        if sampled is not None:
            logger.info_once("Using V2 vocab-parallel %s sampling fast path.", mode)
            output = sampler.make_sampler_output(sampled.to(torch.int64), batch)
            return output, output.num_sampled, output.num_rejected
        return None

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
    ):
        return None
    if (
        mode == "greedy"
        and (
            envs.VLLM_HYBRID_NVFP4_LM_HEAD
            or envs.VLLM_HYBRID_MXFP4_LM_HEAD
            or envs.VLLM_HYBRID_MXFP8_LM_HEAD
        )
        and hasattr(runner.model, "get_top_tokens")
    ):
        tokens = runner.model.get_top_tokens(hidden)
        output = rejection.sample_from_greedy_tokens(tokens, batch)
    elif (
        mode == "topk"
        and not presence_only
        and hasattr(runner.model, "get_topk_candidates")
    ):
        values, ids = runner.model.get_topk_candidates(
            hidden, top_k=top_k, top_p=top_p, temperature=temperature
        )
        output = rejection.sample_from_topk_candidates(values, ids, batch)
    else:
        return None
    logger.info_once("Using V2 vocab-parallel compact %s speculative sampling.", mode)
    return output, output.num_sampled, output.num_rejected
