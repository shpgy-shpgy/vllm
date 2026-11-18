# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.models.qwen3_next import _optional_qwen35_tp2_runner

_ADAPTERS = [
    (
        "QWEN35_NATIVE_P1_TP2",
        "native_p1_tp2_vllm",
        "NATIVE_P1_TP2_ADAPTER_VERSION",
        "native_p1_tp2_runner_cls",
        1,
    ),
    (
        "QWEN35_COOPERATIVE_TP2",
        "cooperative_tp2_vllm",
        "COOPERATIVE_TP2_ADAPTER_VERSION",
        "cooperative_tp2_runner_cls",
        30,
    ),
    (
        "QWEN35_FLASHINFER_P2B_TP2",
        "flashinfer_p2b_tp2_vllm",
        "FLASHINFER_P2B_TP2_ADAPTER_VERSION",
        "flashinfer_p2b_tp2_runner_cls",
        2,
    ),
]


@pytest.mark.parametrize("flag,module,version_name,runner_name,version", _ADAPTERS)
def test_optional_tp2_runner_uses_original_version_contract(
    monkeypatch, flag, module, version_name, runner_name, version
):
    for name, *_ in _ADAPTERS:
        monkeypatch.delenv(name, raising=False)
    assert _optional_qwen35_tp2_runner() is None
    sentinel = object()
    adapter = ModuleType(module)
    setattr(adapter, version_name, version)
    setattr(adapter, runner_name, lambda: sentinel)
    monkeypatch.setitem(sys.modules, module, adapter)
    monkeypatch.setenv(flag, "1")
    assert _optional_qwen35_tp2_runner() is sentinel
    setattr(adapter, version_name, version + 1)
    with pytest.raises(RuntimeError, match="adapter"):
        _optional_qwen35_tp2_runner()


def test_optional_tp2_runners_remain_mutually_exclusive(monkeypatch):
    for name, *_ in _ADAPTERS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(_ADAPTERS[0][0], "1")
    monkeypatch.setenv(_ADAPTERS[1][0], "1")
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        _optional_qwen35_tp2_runner()


def test_sm120_shared_expert_overlap_uses_original_threshold(monkeypatch):
    layer = SharedExperts.__new__(SharedExperts)
    torch.nn.Module.__init__(layer)
    layer._lora_fully_sharded = False
    layer._layer = SimpleNamespace(shard_sequence_parallel=False)
    layer._moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=False, use_fi_nvl_two_sided_kernels=False
        )
    )
    layer._mk_can_overlap_shared_experts = lambda: False
    layer._stream = object()
    monkeypatch.setenv("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", "32")
    with patch(
        "vllm.model_executor.layers.fused_moe.runner.shared_experts.current_platform"
    ) as platform:
        platform.is_cuda.return_value = True
        platform.is_cuda_alike.return_value = True
        platform.get_device_capability.return_value = SimpleNamespace(major=12)
        assert (
            layer._determine_shared_experts_order(torch.empty((4096, 1)))
            == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        )
        assert (
            layer._determine_shared_experts_order(torch.empty((4097, 1)))
            == SharedExpertsOrder.NO_OVERLAP
        )
