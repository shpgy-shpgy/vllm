# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable logit geometry for the qualified 2B MXFP8 runner."""

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def build_logit_geometry(max_num_reqs: int, device: torch.device):
    """Prebuild read-only prefixes used by single-token, non-spec decoding."""
    cu_cpu = np.arange(max_num_reqs + 1, dtype=np.int32)
    cu_gpu = torch.arange(max_num_reqs + 1, dtype=torch.int32, device=device)
    positions = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
    return tuple(
        (cu_cpu[: n + 1], cu_gpu[: n + 1], positions[:n])
        for n in range(max_num_reqs + 1)
    )


def install(worker) -> bool:
    """Set up the same runner-local prefixes used by the Mach 2B profile."""
    runner = worker.model_runner
    cfg = worker.vllm_config
    parallel = cfg.parallel_config
    if (
        getattr(worker, "_mach_auto_size", None) != "2b"
        or hasattr(runner, "_mach_simple_logit_geometry")
        or cfg.speculative_config is not None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.enable_dbo
        or cfg.cache_config.kv_sharing_fast_prefill
    ):
        return False
    with torch.inference_mode():
        runner._mach_simple_logit_geometry = build_logit_geometry(
            runner.max_num_reqs, runner.device
        )
    logger.info("Enabled Mach 2B immutable single-token input geometry")
    return True
