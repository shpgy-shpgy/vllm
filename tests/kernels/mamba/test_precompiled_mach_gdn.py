# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util

import pytest
import torch

from vllm.mach.mxfp6.gdn import persistent
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule_packed_decode,
)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability(120)
    or importlib.util.find_spec("vllm_mach_gdn") is None,
    reason="requires SM120 and the precompiled GDN wheel",
)
@torch.inference_mode()
def test_precompiled_gdn_matches_native_decode(monkeypatch):
    monkeypatch.setenv("VLLM_MACH_GDN_REQUIRE_PRECOMPILED", "1")
    torch.manual_seed(2026)
    for hidden, heads, state_dtype in (
        (2048, 16, torch.float32),
        (2048, 16, torch.float16),
        (5120, 24, torch.bfloat16),
    ):
        rows = 4
        qkv_dim = (16 + heads) * 128
        rand = (
            lambda *shape: torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
            * 0.1
        )
        x = rand(rows, hidden)
        ba_weight = rand(hidden, 2 * heads).contiguous()
        qkv = rand(rows, qkv_dim)
        conv_weight = rand(qkv_dim, 4)
        conv_bias = rand(qkv_dim)
        conv = rand(rows + 1, 3, qkv_dim).transpose(1, 2)
        conv_ref = conv.clone()
        state = rand(rows + 1, heads, 128, 128).to(state_dtype)
        state_ref = state.clone()
        indices = torch.arange(1, rows + 1, device="cuda", dtype=torch.int32)
        a_log = torch.zeros(heads, device="cuda", dtype=torch.float32)
        dt_bias = rand(heads)
        out, _, _ = persistent.execute(
            x,
            ba_weight,
            qkv,
            conv_weight,
            conv_bias,
            conv,
            a_log,
            dt_bias,
            128**-0.5,
            state,
            indices,
        )
        ba = torch.nn.functional.linear(x, ba_weight.T.contiguous())
        b, a = ba.chunk(2, dim=-1)
        conv_qkv = causal_conv1d_update(
            qkv.clone(),
            conv_ref,
            conv_weight,
            conv_bias,
            "silu",
            conv_state_indices=indices,
            validate_data=False,
        )
        expected = torch.empty_like(out)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=conv_qkv,
            a=a.contiguous(),
            b=b.contiguous(),
            A_log=a_log,
            dt_bias=dt_bias,
            scale=128**-0.5,
            initial_state=state_ref,
            out=expected,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
        torch.cuda.synchronize()
        assert torch.equal(conv, conv_ref)
        for name, result, reference in (
            ("output", out, expected),
            ("state", state, state_ref),
        ):
            relative = (
                result.float() - reference.float()
            ).norm() / reference.float().norm()
            print(
                hidden,
                str(state_dtype),
                name,
                "relative_error",
                relative.item(),
                flush=True,
            )
            assert relative < 0.02
    print("loaded", persistent.compiled_variant_keys(), flush=True)
