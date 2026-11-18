# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Refresh stable 2B sampler metadata only when requests change."""

import os
from functools import wraps
from types import MethodType

from vllm.logger import init_logger

logger = init_logger(__name__)
_STATE = "_mach_2b_sampler_metadata"


def _static_request(params):
    return (
        getattr(params, "min_tokens", 0) == 0
        and all(
            getattr(params, name, None) is None
            for name in (
                "structured_outputs",
                "thinking_token_budget",
                "logprobs",
                "prompt_logprobs",
                "logprob_token_ids",
            )
        )
        and not any(
            getattr(params, name, None)
            for name in (
                "extra_args",
                "logits_processors",
                "logit_bias",
                "allowed_token_ids",
                "bad_words_token_ids",
            )
        )
    )


class _RefreshState:
    def __init__(self, sampler, req_states, processor_types):
        self.sampler = sampler
        self.req_states = req_states
        self.processor_types = processor_types
        self.processors = tuple(sampler.logits_processors)
        self.original_add = sampler.add_request
        self.original_refresh = sampler.apply_staged_writes
        self.dirty = True
        self.unmapped = False
        self.unsupported = set()
        self.admissions = self.refreshes = self.skips = self.fallbacks = 0

    def supported(self):
        sampler = self.sampler
        current = sampler.logits_processors
        return (
            len(current) == 3
            and tuple(map(type, current)) == self.processor_types
            and all(a is b for a, b in zip(current, self.processors))
            and current[1] is sampler.penalties_state
            and not sampler.thinking_budget_state.enabled
            and sampler.trace_replay_state is None
            and not sampler.return_sampling_mask
            and not sampler.compute_nans
            and not sampler.use_fp64_gumbel
        )

    def add(self, req_idx, params):
        self.dirty = True
        result = self.original_add(req_idx, params)
        req_id = self.req_states.index_to_req_id.get(req_idx)
        if req_id is None:
            self.unmapped = True
        else:
            self.unmapped = False
            if _static_request(params):
                self.unsupported.discard(req_id)
            else:
                self.unsupported.add(req_id)
        self.admissions += 1
        return result

    def refresh(self):
        if self.unsupported:
            self.unsupported.intersection_update(self.req_states.req_id_to_index)
        eligible = not self.unsupported and not self.unmapped and self.supported()
        if eligible and not self.dirty:
            self.skips += 1
            return None
        result = self.original_refresh()
        self.refreshes += 1
        self.fallbacks += not eligible
        self.dirty = not eligible
        return result


def install_sampler(sampler, req_states) -> bool:
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    if (
        type(sampler) is not Sampler
        or hasattr(sampler, _STATE)
        or "add_request" in vars(sampler)
        or "apply_staged_writes" in vars(sampler)
    ):
        return False
    state = _RefreshState(
        sampler, req_states, (LogitBiasState, PenaltiesState, BadWordsState)
    )
    if not state.supported():
        return False

    @wraps(Sampler.add_request)
    def add(self, req_idx, sampling_params):
        return state.add(req_idx, sampling_params)

    @wraps(Sampler.apply_staged_writes)
    def refresh(self):
        return state.refresh()

    sampler.add_request = MethodType(add, sampler)  # type: ignore[method-assign]
    sampler.apply_staged_writes = MethodType(refresh, sampler)  # type: ignore[method-assign]
    setattr(sampler, _STATE, state)
    return True


def install(worker) -> bool:
    runner = worker.model_runner
    if (
        getattr(worker, "_mach_auto_size", None) != "2b"
        or os.environ.get("VLLM_MACH_MXFP8_MODE", "production") != "production"
        or worker.vllm_config.cache_config.mamba_ssm_cache_dtype
        not in ("float32", "bfloat16")
        or getattr(runner, "_hybrid_nvfp4_context", None) is None
    ):
        return False
    if not install_sampler(runner.sampler, runner.req_states):
        return False
    logger.info("Enabled Mach 2B stable sampler metadata refresh")
    return True
