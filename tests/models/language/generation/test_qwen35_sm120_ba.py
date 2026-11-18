# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import os

import pytest

from vllm.platforms import current_platform

from ...utils import check_logprobs_close


def _ba_layers(model):
    eligible_device = current_platform.is_cuda() and (
        current_platform.is_device_capability(120)
    )
    has_b12x = importlib.util.find_spec("b12x") is not None
    count = sum(
        getattr(module, "_sm120_ba_private_weight", None) is not None
        for module in model.modules()
    )
    return count, eligible_device and has_b12x


@pytest.mark.hybrid_model
def test_qwen35_ba_gemv_matches_linear(vllm_runner, monkeypatch):
    """Compare the optional BA path with the same real checkpoint and graph."""
    import vllm.envs as envs

    model = os.environ.get("QWEN35_TEST_MODEL", "Qwen/Qwen3.5-2B")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_HYBRID_NVFP4_LM_HEAD", "0")
    prompts = [
        "The capital of France is",
        "2 + 3 =",
        "A fast kernel improves inference by",
        "The largest planet in the solar system is",
    ]
    outputs = []
    for enabled in (False, True):
        monkeypatch.setenv("VLLM_MXFP6_SM120_BA_GEMV", str(int(enabled)))
        envs.disable_envs_cache()
        with vllm_runner(
            model,
            dtype="bfloat16",
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=4,
            gpu_memory_utilization=0.5,
            enable_prefix_caching=False,
            enable_flashinfer_autotune=False,
            limit_mm_per_prompt={"image": 0, "video": 0},
            compilation_config={
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 4],
            },
        ) as runner:
            ((count, capable),) = runner.apply_model(_ba_layers)
            assert count == (18 if enabled and capable else 0)
            outputs.append(runner.generate_greedy_logprobs(prompts, 16, 5))

    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="linear",
        name_1="SM120 BA GEMV",
    )
