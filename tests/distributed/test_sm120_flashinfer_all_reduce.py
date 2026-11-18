# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the SM120 TP2 direct FlashInfer all-reduce, including replay."""

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

from tests.utils import ensure_current_vllm_config, init_test_distributed_environment
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.distributed.device_communicators.flashinfer_all_reduce import (
    FlashInferAllReduce,
    has_validated_sm120_flashinfer,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port


@ensure_current_vllm_config()
def _worker(local_rank, port):
    torch.accelerator.set_device_index(local_rank)
    init_test_distributed_environment(2, 1, local_rank, port, local_rank=local_rank)
    group = get_tp_group().cpu_group
    comm = FlashInferAllReduce(group, torch.device(f"cuda:{local_rank}"))
    x = torch.full((4, 2048), local_rank + 1, dtype=torch.bfloat16, device="cuda")
    assert comm.should_use_fi_ar(x)
    assert comm._trtllm_allreduce_op is not None
    out = comm.all_reduce(x)
    torch.testing.assert_close(out, torch.full_like(out, 3))
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = comm.all_reduce(x)
    x.fill_(local_rank + 3)
    dist.barrier(group=group)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, torch.full_like(out, 7))
    cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="SM120 required",
)
def test_validated_sm120_tp2_direct_allreduce_and_graph():
    if current_platform.device_count() < 2 or not has_validated_sm120_flashinfer():
        pytest.skip("Requires two GPUs and the validated FlashInfer SM120 build")
    spawn(_worker, args=(str(get_open_port()),), nprocs=2, join=True)
