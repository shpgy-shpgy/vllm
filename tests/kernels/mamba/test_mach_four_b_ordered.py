# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode as stock,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120",
)


def reference(qkv, a, b, a_log, bias, base, out, indices):
    stock(qkv, a, b, a_log, bias, 128**-0.5, base, out, indices, True)


@pytest.mark.parametrize("rows", [4, 16, 48])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_four_b_full_dispatch_preserves_stock_recurrence(rows, dtype):
    from vllm.mach.mxfp6.gdn import (
        champion_ordered_full_m4_m16_deferred_dispatch as full,
    )
    from vllm.mach.mxfp6.gdn.ordered_m16_deferred import allocate, materialize_slots

    torch.manual_seed(81)
    base = torch.randn(rows + 2, 32, 128, 128, device="cuda", dtype=dtype)
    expected = base.clone()
    scratch = allocate(rows + 2, base.device)
    qkv = torch.randn(rows, 12288, device="cuda", dtype=torch.bfloat16)[:, :8192]
    a = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    a_log = torch.randn(32, device="cuda") - 2
    bias = torch.randn(32, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(rows, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
    expected_out = torch.empty_like(out)
    ids = torch.arange(1, rows + 1, device="cuda", dtype=torch.int32)
    for _ in range(9):
        qkv.normal_()
        full.decode(qkv, a, b, a_log, bias, base, out, ids, scratch)
        reference(qkv, a, b, a_log, bias, expected, expected_out, ids)
        torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
    materialize_slots(base, ids, scratch)
    torch.testing.assert_close(base, expected, rtol=0, atol=0)
