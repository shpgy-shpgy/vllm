# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reserve memory for caller-owned ordered GDN state before cache planning."""

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def _is_qwen35_shape(config, shape: tuple[int, int, int]) -> bool:
    model = getattr(config, "model_config", None)
    text = getattr(model, "hf_text_config", None)
    return (
        getattr(text, "model_type", None) == "qwen3_5_text"
        and tuple(
            getattr(text, name, None)
            for name in ("hidden_size", "intermediate_size", "num_hidden_layers")
        )
        == shape
    )


def _two_b_ordered_enabled(worker) -> bool:
    """Use the explicit override or the profile-qualified pure/mixed default."""
    return envs.VLLM_MACH_MXFP8_2B_GDN_ORDERED


def _four_b_bf16_scratch_enabled(worker) -> bool:
    """Reserve scratch for the model-gated 4B BF16 ordered route."""
    if not getattr(
        worker.model_runner.get_model(), "_mach_ordered_gdn_prepared", False
    ):
        return False
    if envs.VLLM_MACH_MXFP8_4B_GDN_FULL:
        # Explicit full-M FP32 also owns a separate deferred scratch pool.
        return True
    config = worker.vllm_config
    return (
        _is_qwen35_shape(config, (2560, 9216, 32))
        and config.use_v2_model_runner
        and config.parallel_config.tensor_parallel_size == 1
        and config.cache_config.mamba_ssm_cache_dtype == "bfloat16"
    )


def reserve_state_scratch(worker, available: int) -> int:
    """Budget separate W4 storage before the engine assigns KV-cache pages.

    Plan on copies with the original budget, then reserve that upper bound.
    The real (smaller) pool cannot require more scratch than this plan.
    """
    two_b = _two_b_ordered_enabled(worker)
    four_b = _four_b_bf16_scratch_enabled(worker)
    if not (two_b or four_b):
        return available
    from copy import copy, deepcopy

    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        get_kv_cache_configs,
    )

    cfg = worker.vllm_config
    parallel = cfg.parallel_config
    if any(
        getattr(parallel, name) != 1
        for name in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "data_parallel_size",
        )
    ):
        raise ValueError("Deferred scratch budgeting currently requires TP/PP/DP=1")
    if cfg.cache_config.num_gpu_blocks_override is not None:
        raise ValueError("Fixed KV block count cannot reserve dynamic GDN scratch")
    # Compilation config holds live model parameters, which must never be
    # deep-copied. The planner only mutates model/cache configuration fields.
    planning = copy(cfg)
    planning.model_config = copy(cfg.model_config)
    planning.cache_config = copy(cfg.cache_config)
    specs = [deepcopy(worker.get_kv_cache_spec())]
    groups = get_global_kv_cache_groups(planning, specs)
    plan = get_kv_cache_configs(planning, specs, [available], groups)[0]
    if _is_qwen35_shape(cfg, (2048, 6144, 24)):
        heads, layers = 16, 18
    elif _is_qwen35_shape(cfg, (2560, 9216, 32)):
        heads, layers = 32, 24
    else:
        heads, layers = (16, 18) if two_b else (32, 24)
    per_page = heads * (4 * 128 * 2 + 4 * 4 + 4 * 2) * 4
    pages = plan.num_blocks + cfg.scheduler_config.max_num_seqs + 1
    reserved = pages * per_page * layers
    if reserved >= available:
        raise ValueError("Insufficient KV budget for separate ordered GDN scratch")
    worker._mach_state_scratch_reserved = reserved
    logger.info(
        "Reserving %.2f MiB for ordered GDN scratch (KV budget %.2f MiB)",
        reserved / 2**20,
        (available - reserved) / 2**20,
    )
    return available - reserved
