# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.model_executor.layers.mamba.ops.sm120_ba import _ba_impl


def test_ba_projection_falls_back_for_cpu():
    torch.manual_seed(0)
    x = torch.randn(4, 2048, dtype=torch.bfloat16)
    weight = torch.randn(32, 2048, dtype=torch.bfloat16)
    private = weight.clone()
    assert torch.equal(
        _ba_impl(x, weight, private), torch.nn.functional.linear(x, weight)
    )


def test_ba_projection_fake_op_preserves_shape_and_dtype():
    with FakeTensorMode():
        x = torch.empty((4, 2048), dtype=torch.bfloat16)
        weight = torch.empty((32, 2048), dtype=torch.bfloat16)
        result = torch.ops.vllm.sm120_qwen35_ba(x, weight, weight)
    assert result.shape == (4, 32)
    assert result.dtype == torch.bfloat16
