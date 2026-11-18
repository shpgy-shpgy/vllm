# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V1 vocab-parallel sampling without a full-vocabulary gather."""

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm import envs
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.ops.penalties import _convert_to_tensors
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)


def _can_sample_global_argmax(
    self,
    scheduler_output: "SchedulerOutput",
    spec_decode_metadata: SpecDecodeMetadata | None,
) -> bool:
    """Narrow guard for vocab-parallel greedy argmax sampling."""

    def reject(reason: str) -> bool:
        return False

    if self.broadcast_pp_output or spec_decode_metadata is not None:
        return reject("pipeline broadcast or spec decode is active")
    if scheduler_output.has_structured_output_requests:
        return reject("structured output is active")
    if not hasattr(self.model, "get_top_tokens"):
        return reject(f"model wrapper lacks method: {type(self.model).__name__}")
    if self.sampler.logprobs_mode in ("processed_logits", "processed_logprobs"):
        return reject(f"unsupported logprobs mode {self.sampler.logprobs_mode}")

    sampling_metadata = self.input_batch.sampling_metadata
    if not sampling_metadata.all_greedy:
        return reject(
            "not all requests are greedy: "
            f"all_greedy={sampling_metadata.all_greedy}, "
            f"all_random={sampling_metadata.all_random}"
        )
    if sampling_metadata.generators:
        return reject("per-request generators are active")
    active_non_argmax_logitsprocs = []
    for logitproc in sampling_metadata.logitsprocs.non_argmax_invariant:
        biases = getattr(logitproc, "biases", None)
        if biases is not None:
            if biases:
                active_non_argmax_logitsprocs.append(type(logitproc).__name__)
            continue
        min_toks = getattr(logitproc, "min_toks", None)
        if min_toks is not None:
            if min_toks:
                active_non_argmax_logitsprocs.append(type(logitproc).__name__)
            continue
        active_non_argmax_logitsprocs.append(type(logitproc).__name__)
    if (
        sampling_metadata.max_num_logprobs is not None
        or sampling_metadata.logprob_token_ids
        or sampling_metadata.allowed_token_ids_mask is not None
        or sampling_metadata.bad_words_token_ids
        or not sampling_metadata.no_penalties
        or active_non_argmax_logitsprocs
    ):
        return reject(
            "unsupported sampling feature: "
            f"max_num_logprobs={sampling_metadata.max_num_logprobs}, "
            f"logprob_token_ids={bool(sampling_metadata.logprob_token_ids)}, "
            f"allowed={sampling_metadata.allowed_token_ids_mask is not None}, "
            f"bad_words={bool(sampling_metadata.bad_words_token_ids)}, "
            f"no_penalties={sampling_metadata.no_penalties}, "
            f"argmax_inv={len(sampling_metadata.logitsprocs.argmax_invariant)}, "
            f"active_non_argmax={active_non_argmax_logitsprocs}"
        )
    holder = getattr(sampling_metadata, "thinking_budget_state_holder", None)
    if holder is not None and holder.has_tracked_requests():
        return reject("thinking budget state is active")

    num_reqs = self.input_batch.num_reqs
    temperature_cpu = self.input_batch.temperature_cpu[:num_reqs]
    if not np.all(temperature_cpu == 0.0):
        return reject(
            f"temperature_cpu is not uniformly greedy: {temperature_cpu[:4].tolist()}"
        )
    return True


def _get_global_full_sampling_temperature(
    self,
    scheduler_output: "SchedulerOutput",
    spec_decode_metadata: SpecDecodeMetadata | None,
) -> float | None:
    """Return uniform temperature for full-distribution compact TP sampling."""

    def reject(reason: str) -> float | None:
        return None

    if self.broadcast_pp_output or spec_decode_metadata is not None:
        return reject("pipeline broadcast or spec decode is active")
    if scheduler_output.has_structured_output_requests:
        return reject("structured output is active")
    if not hasattr(self.model, "sample_full_tokens"):
        return reject(f"model wrapper lacks method: {type(self.model).__name__}")
    if self.sampler.logprobs_mode in ("processed_logits", "processed_logprobs"):
        return reject(f"unsupported logprobs mode {self.sampler.logprobs_mode}")

    sampling_metadata = self.input_batch.sampling_metadata
    if not sampling_metadata.all_random:
        return reject(
            "not all requests are random: "
            f"all_greedy={sampling_metadata.all_greedy}, "
            f"all_random={sampling_metadata.all_random}"
        )
    if sampling_metadata.generators:
        return reject("per-request generators are active")
    if self.sampler.use_fp64_gumbel:
        return reject("fp64 gumbel sampling is active")
    if (
        sampling_metadata.max_num_logprobs is not None
        or sampling_metadata.logprob_token_ids
        or sampling_metadata.allowed_token_ids_mask is not None
        or sampling_metadata.bad_words_token_ids
        or not sampling_metadata.no_penalties
        or sampling_metadata.top_k is not None
        or sampling_metadata.top_p is not None
    ):
        return reject("unsupported sampling feature is active")
    active_logitsprocs = []
    for logitproc in sampling_metadata.logitsprocs.all:
        biases = getattr(logitproc, "biases", None)
        if biases is not None:
            if biases:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        min_toks = getattr(logitproc, "min_toks", None)
        if min_toks is not None:
            if min_toks:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        min_p_count = getattr(logitproc, "min_p_count", None)
        if min_p_count is not None:
            if min_p_count:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        active_logitsprocs.append(type(logitproc).__name__)
    if active_logitsprocs:
        return reject(f"logits processors are active: {active_logitsprocs}")
    holder = getattr(sampling_metadata, "thinking_budget_state_holder", None)
    if holder is not None and holder.has_tracked_requests():
        return reject("thinking budget state is active")

    num_reqs = self.input_batch.num_reqs
    if num_reqs == 0:
        return reject("empty batch")
    temperature_cpu = self.input_batch.temperature_cpu[:num_reqs]
    temperature = float(temperature_cpu[0])
    if temperature <= 1e-5:
        return reject(f"temperature is not random: {temperature}")
    if not np.all(temperature_cpu == temperature):
        return reject("temperature is not uniform")
    return temperature


def _get_global_topk_sampling_params(
    self,
    scheduler_output: "SchedulerOutput",
    spec_decode_metadata: SpecDecodeMetadata | None,
) -> tuple[int, float, float] | None:
    """Return uniform top-k sampling params for the compact TP path."""

    def reject(reason: str) -> tuple[int, float, float] | None:
        return None

    if self.broadcast_pp_output or spec_decode_metadata is not None:
        return reject("pipeline broadcast or spec decode is active")
    if scheduler_output.has_structured_output_requests:
        return reject("structured output is active")
    if not hasattr(self.model, "sample_topk_tokens"):
        return reject(f"model wrapper lacks method: {type(self.model).__name__}")
    if self.sampler.logprobs_mode in ("processed_logits", "processed_logprobs"):
        return reject(f"unsupported logprobs mode {self.sampler.logprobs_mode}")

    sampling_metadata = self.input_batch.sampling_metadata
    if not sampling_metadata.all_random:
        return reject(
            "not all requests are random: "
            f"all_greedy={sampling_metadata.all_greedy}, "
            f"all_random={sampling_metadata.all_random}"
        )
    if sampling_metadata.generators:
        return reject("per-request generators are active")
    if self.sampler.use_fp64_gumbel:
        return reject("fp64 gumbel sampling is active")
    allow_presence_only_penalty = sampling_metadata.presence_penalties_only
    if (
        sampling_metadata.max_num_logprobs is not None
        or sampling_metadata.logprob_token_ids
        or sampling_metadata.allowed_token_ids_mask is not None
        or sampling_metadata.bad_words_token_ids
        or (not sampling_metadata.no_penalties and not allow_presence_only_penalty)
    ):
        return reject("unsupported sampling feature is active")
    active_logitsprocs = []
    for logitproc in sampling_metadata.logitsprocs.all:
        biases = getattr(logitproc, "biases", None)
        if biases is not None:
            if biases:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        min_toks = getattr(logitproc, "min_toks", None)
        if min_toks is not None:
            if min_toks:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        min_p_count = getattr(logitproc, "min_p_count", None)
        if min_p_count is not None:
            if min_p_count:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        active_logitsprocs.append(type(logitproc).__name__)
    if active_logitsprocs:
        return reject(f"logits processors are active: {active_logitsprocs}")
    holder = getattr(sampling_metadata, "thinking_budget_state_holder", None)
    if holder is not None and holder.has_tracked_requests():
        return reject("thinking budget state is active")
    if (
        sampling_metadata.top_k is None
        or sampling_metadata.top_k_max is None
        or sampling_metadata.top_k_max > 64
    ):
        return reject("top-k/top-p are missing or too large")

    num_reqs = self.input_batch.num_reqs
    if num_reqs == 0:
        return reject("empty batch")

    top_k_cpu = self.input_batch.top_k_cpu[:num_reqs]
    top_p_cpu = self.input_batch.top_p_cpu[:num_reqs]
    temperature_cpu = self.input_batch.temperature_cpu[:num_reqs]

    top_k = int(top_k_cpu[0])
    has_top_p = sampling_metadata.top_p is not None
    top_p = float(top_p_cpu[0]) if has_top_p else 1.0
    temperature = float(temperature_cpu[0])
    if top_k <= 0 or top_k > 64 or top_p <= 0.0 or top_p > 1.0 or temperature <= 1e-5:
        return reject(
            "unsupported top-k/top-p/temperature values: "
            f"top_k={top_k}, top_p={top_p}, temperature={temperature}"
        )
    if not np.all(top_k_cpu == top_k):
        return reject("top_k is not uniform")
    if has_top_p and not np.all(top_p_cpu == top_p):
        return reject("top_p is not uniform")
    if not np.all(temperature_cpu == temperature):
        return reject("temperature is not uniform")

    return top_k, top_p, temperature


def _get_spec_decode_topk_sampling_params(
    self,
    scheduler_output: "SchedulerOutput",
    spec_decode_metadata: SpecDecodeMetadata | None,
) -> tuple[int, float, float] | None:
    """Return uniform top-k params for compact speculative sampling."""

    def reject(reason: str) -> tuple[int, float, float] | None:
        return None

    if self.broadcast_pp_output or spec_decode_metadata is None:
        return reject("not a local speculative decode path")
    if scheduler_output.has_structured_output_requests:
        return reject("structured output is active")
    if not hasattr(self.model, "get_topk_candidates"):
        return reject(f"model wrapper lacks method: {type(self.model).__name__}")
    if self.rejection_sampler is None:
        return reject("rejection sampler is unavailable")
    if getattr(self.rejection_sampler, "synthetic_mode", False):
        return reject("synthetic rejection sampling is active")
    if self.sampler.logprobs_mode in ("processed_logits", "processed_logprobs"):
        return reject(f"unsupported logprobs mode {self.sampler.logprobs_mode}")

    sampling_metadata = self.input_batch.sampling_metadata
    if not sampling_metadata.all_random:
        return reject(
            "not all requests are random: "
            f"all_greedy={sampling_metadata.all_greedy}, "
            f"all_random={sampling_metadata.all_random}"
        )
    if sampling_metadata.generators:
        return reject("per-request generators are active")
    if self.sampler.use_fp64_gumbel:
        return reject("fp64 gumbel sampling is active")
    allow_presence_only_penalty = sampling_metadata.presence_penalties_only
    if (
        sampling_metadata.max_num_logprobs is not None
        or sampling_metadata.logprob_token_ids
        or sampling_metadata.allowed_token_ids_mask is not None
        or sampling_metadata.bad_words_token_ids
        or (not sampling_metadata.no_penalties and not allow_presence_only_penalty)
    ):
        return reject("unsupported sampling feature is active")
    active_logitsprocs = []
    for logitproc in sampling_metadata.logitsprocs.all:
        biases = getattr(logitproc, "biases", None)
        if biases is not None:
            if biases:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        min_toks = getattr(logitproc, "min_toks", None)
        if min_toks is not None:
            if min_toks:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        min_p_count = getattr(logitproc, "min_p_count", None)
        if min_p_count is not None:
            if min_p_count:
                active_logitsprocs.append(type(logitproc).__name__)
            continue
        active_logitsprocs.append(type(logitproc).__name__)
    if active_logitsprocs:
        return reject(f"logits processors are active: {active_logitsprocs}")
    holder = getattr(sampling_metadata, "thinking_budget_state_holder", None)
    if holder is not None and holder.has_tracked_requests():
        return reject("thinking budget state is active")
    if (
        sampling_metadata.top_k is None
        or sampling_metadata.top_k_max is None
        or sampling_metadata.top_k_max > 64
    ):
        return reject("top-k/top-p are missing or too large")

    num_reqs = self.input_batch.num_reqs
    if num_reqs == 0:
        return reject("empty batch")

    top_k_cpu = self.input_batch.top_k_cpu[:num_reqs]
    top_p_cpu = self.input_batch.top_p_cpu[:num_reqs]
    temperature_cpu = self.input_batch.temperature_cpu[:num_reqs]

    top_k = int(top_k_cpu[0])
    has_top_p = sampling_metadata.top_p is not None
    top_p = float(top_p_cpu[0]) if has_top_p else 1.0
    temperature = float(temperature_cpu[0])
    if top_k <= 0 or top_k > 64 or top_p <= 0.0 or top_p > 1.0 or temperature <= 1e-5:
        return reject(
            "unsupported top-k/top-p/temperature values: "
            f"top_k={top_k}, top_p={top_p}, temperature={temperature}"
        )
    if not np.all(top_k_cpu == top_k):
        return reject("top_k is not uniform")
    if has_top_p and not np.all(top_p_cpu == top_p):
        return reject("top_p is not uniform")
    if not np.all(temperature_cpu == temperature):
        return reject("temperature is not uniform")

    return top_k, top_p, temperature


def _presence_inputs(runner, metadata, num_rows, device):
    """Use refreshed request histories, including speculative draft tokens."""
    sampling = runner.input_batch.sampling_metadata
    runner.input_batch.update_async_output_token_ids()
    if runner.use_async_scheduling and runner._draft_token_req_ids is not None:
        draft_ids, _ = runner._get_draft_token_ids_cpu()
        runner.input_batch.update_async_spec_token_ids(draft_ids)
    histories = sampling.output_token_ids
    vocab_size = runner.input_batch.vocab_size
    if metadata is None:
        if len(histories) != num_rows:
            return None
        return sampling.presence_penalties, _convert_to_tensors(
            histories, vocab_size, device
        )

    if sampling.spec_token_ids is None:
        return None
    target_histories = RejectionSampler._combine_outputs_with_spec_tokens(
        histories, sampling.spec_token_ids
    )
    bonus_histories = Sampler._combine_outputs_with_spec_tokens(
        histories, sampling.spec_token_ids
    )
    if len(target_histories) != sum(metadata.num_draft_tokens) or len(
        bonus_histories
    ) != len(metadata.num_draft_tokens):
        return None
    target = (
        _convert_to_tensors(target_histories, vocab_size, device)
        if target_histories
        else torch.empty((0, 0), dtype=torch.int64, device=device)
    )
    bonus = _convert_to_tensors(bonus_histories, vocab_size, device)
    output = torch.full(
        (num_rows, max(target.shape[1], bonus.shape[1])),
        vocab_size,
        dtype=torch.int64,
        device=device,
    )
    target_indices = metadata.target_logits_indices.to(torch.int64)
    bonus_indices = metadata.bonus_logits_indices.to(torch.int64)
    output[target_indices, : target.shape[1]] = target
    output[bonus_indices, : bonus.shape[1]] = bonus
    repeats = torch.tensor(metadata.num_draft_tokens, device="cpu")
    request_indices = (
        torch.arange(len(metadata.num_draft_tokens))
        .repeat_interleave(repeats)
        .to(device, non_blocking=True)
    )
    penalties = torch.empty(
        num_rows, dtype=sampling.presence_penalties.dtype, device=device
    )
    penalties[target_indices] = sampling.presence_penalties[request_indices]
    penalties[bonus_indices] = sampling.presence_penalties[
        : len(metadata.num_draft_tokens)
    ]
    return penalties, output


def try_sample(runner, hidden_states, scheduler_output, spec_decode_metadata):
    """Return a compact sample when the source branch's policy permits it."""
    if envs.VLLM_COMPUTE_NANS_IN_LOGITS:
        return None
    sampling = runner.input_batch.sampling_metadata
    if spec_decode_metadata is not None:
        if (
            runner.rejection_sampler is None
            or runner.rejection_sampler.use_fly
            or runner._draft_probs is not None
        ):
            return None
        params = _get_spec_decode_topk_sampling_params(
            runner, scheduler_output, spec_decode_metadata
        )
        if params is None:
            return None
        top_k, top_p, temperature = params
        presence, histories = None, None
        if not sampling.no_penalties:
            values = _presence_inputs(
                runner,
                spec_decode_metadata,
                hidden_states.shape[0],
                hidden_states.device,
            )
            if values is None:
                return None
            presence, histories = values
        logits, ids = runner.model.get_topk_candidates(
            hidden_states,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            presence_penalties=presence,
            output_token_ids=histories,
        )
        result = runner.rejection_sampler.sample_from_topk_candidates(
            spec_decode_metadata, logits, ids, sampling
        )
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            tp_group.broadcast(result.sampled_token_ids, src=0)
        logger.info_once(
            "Using V1 vocab-parallel compact top-k speculative sampling fast path."
        )
        return result

    if _can_sample_global_argmax(runner, scheduler_output, None):
        sampled = runner.model.get_top_tokens(hidden_states)
        mode = "greedy"
    else:
        temperature = _get_global_full_sampling_temperature(
            runner, scheduler_output, None
        )
        if temperature is not None:
            sampled = runner.model.sample_full_tokens(
                hidden_states, temperature=temperature
            )
            mode = "full"
        else:
            params = _get_global_topk_sampling_params(runner, scheduler_output, None)
            if params is None:
                return None
            top_k, top_p, temperature = params
            presence, histories = None, None
            if not sampling.no_penalties:
                values = _presence_inputs(
                    runner, None, hidden_states.shape[0], hidden_states.device
                )
                if values is None:
                    return None
                presence, histories = values
            sampled = runner.model.sample_topk_tokens(
                hidden_states,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                presence_penalties=presence,
                output_token_ids=histories,
            )
            mode = "top-k"
    logger.info_once("Using V1 vocab-parallel %s sampling fast path.", mode)
    return SamplerOutput(
        sampled_token_ids=sampled.to(torch.int32).unsqueeze(-1), logprobs_tensors=None
    )
