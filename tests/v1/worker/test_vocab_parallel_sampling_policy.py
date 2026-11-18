# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS


def _make_fast_path_sampler(
    temperatures: list[float],
    *,
    top_k: int = 100,
    top_p: float = 1.0,
    min_p: float = 0.0,
    num_logprobs: int = NO_LOGPROBS,
    num_logprob_token_ids: int = 0,
    use_penalty: bool = False,
    presence_only_penalty: bool = False,
    use_logit_bias: bool = False,
    num_bad_words: int = 0,
    explicit_seed: bool = False,
    use_fp64_gumbel: bool = False,
) -> tuple[Sampler, SimpleNamespace]:
    num_reqs = len(temperatures)
    idx_mapping = np.arange(num_reqs, dtype=np.int32)
    sampling_states = SimpleNamespace(
        vocab_size=100,
        temperature=SimpleNamespace(np=np.asarray(temperatures, dtype=np.float32)),
        top_k=SimpleNamespace(np=np.full(num_reqs, top_k, dtype=np.int32)),
        top_p=SimpleNamespace(np=np.full(num_reqs, top_p, dtype=np.float32)),
        min_p=SimpleNamespace(np=np.full(num_reqs, min_p, dtype=np.float32)),
        max_num_logprobs=lambda _: num_logprobs,
        any_explicit_seed=lambda _: explicit_seed,
    )
    sampler = Sampler.__new__(Sampler)
    sampler.compute_nans = False
    sampler.return_sampling_mask = False
    sampler.trace_replay_state = None
    sampler._extra_logits_processing = np.zeros(num_reqs, dtype=np.bool_)
    sampler.use_fp64_gumbel = use_fp64_gumbel
    sampler.sampling_states = sampling_states
    any_penalty = use_penalty or presence_only_penalty
    sampler.penalties_state = SimpleNamespace(
        use_penalty=np.full(num_reqs, any_penalty, dtype=np.bool_),
        repetition_penalty=SimpleNamespace(np=np.ones(num_reqs, dtype=np.float32)),
        frequency_penalty=SimpleNamespace(
            np=np.full(num_reqs, 0.1 if use_penalty else 0.0, dtype=np.float32)
        ),
        presence_penalty=SimpleNamespace(
            np=np.full(
                num_reqs,
                0.1 if presence_only_penalty else 0.0,
                dtype=np.float32,
            )
        ),
    )
    sampler.logit_bias_state = SimpleNamespace(
        use_logit_bias=np.full(num_reqs, use_logit_bias, dtype=np.bool_)
    )
    sampler.bad_words_state = SimpleNamespace(
        num_bad_words=SimpleNamespace(
            np=np.full(num_reqs, num_bad_words, dtype=np.int32)
        )
    )
    sampler.logprob_token_ids_state = SimpleNamespace(
        max_num_token_ids=lambda _: num_logprob_token_ids
    )
    return sampler, SimpleNamespace(idx_mapping_np=idx_mapping)


@pytest.mark.parametrize(
    ("temperatures", "top_k", "top_p", "expected_mode"),
    [
        ([0.0], 100, 1.0, "greedy"),
        ([1.0, 1.0], 100, 1.0, "full"),
        ([0.7, 0.7], 20, 0.9, "topk"),
        ([0.7, 0.8], 20, 0.9, None),
    ],
)
def test_vocab_parallel_sampling_modes(
    temperatures: list[float],
    top_k: int,
    top_p: float,
    expected_mode: str | None,
) -> None:
    sampler, input_batch = _make_fast_path_sampler(
        temperatures, top_k=top_k, top_p=top_p
    )
    params = sampler.get_vocab_parallel_sampling_params(input_batch)
    assert (params[0] if params is not None else None) == expected_mode


def test_vocab_parallel_topk_supports_presence_only_penalty() -> None:
    sampler, input_batch = _make_fast_path_sampler(
        [0.7], top_k=20, top_p=0.9, presence_only_penalty=True
    )
    params = sampler.get_vocab_parallel_sampling_params(input_batch)
    assert params is not None
    assert params[0] == "topk"
    assert params[4]


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_vocab_parallel_non_topk_falls_back_for_presence_penalty(
    temperature: float,
) -> None:
    sampler, input_batch = _make_fast_path_sampler(
        [temperature], presence_only_penalty=True
    )
    assert sampler.get_vocab_parallel_sampling_params(input_batch) is None


@pytest.mark.parametrize(
    "unsupported_params",
    [
        {"num_logprobs": 1},
        {"num_logprob_token_ids": 1},
        {"use_penalty": True},
        {"use_logit_bias": True},
        {"num_bad_words": 1},
        {"explicit_seed": True},
        {"use_fp64_gumbel": True},
        {"min_p": 0.1},
        {"top_k": 65},
    ],
)
def test_vocab_parallel_sampling_falls_back_for_unsupported_features(
    unsupported_params: dict[str, Any],
) -> None:
    params: dict[str, Any] = {"top_k": 20, "top_p": 0.9}
    params.update(unsupported_params)
    sampler, input_batch = _make_fast_path_sampler([0.7], **params)
    assert sampler.get_vocab_parallel_sampling_params(input_batch) is None


@pytest.mark.parametrize("flag", ["sampling_mask", "trace_replay", "custom_processor"])
def test_new_runtime_features_preserve_full_sampling(flag: str) -> None:
    sampler, batch = _make_fast_path_sampler([0.7], top_k=20, top_p=0.9)
    if flag == "sampling_mask":
        sampler.return_sampling_mask = True
    elif flag == "trace_replay":
        sampler.trace_replay_state = object()
    else:
        sampler._extra_logits_processing[0] = True
    assert sampler.get_vocab_parallel_sampling_params(batch) is None
