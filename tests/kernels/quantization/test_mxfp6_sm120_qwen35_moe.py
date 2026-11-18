# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.mxfp6_sm120_moe import (
    mxfp6_sm120_grouped_gemm,
    mxfp6_sm120_quantize_mxfp8,
    mxfp6_sm120_reduce,
    mxfp6_sm120_route,
    mxfp6_sm120_silu_grouped_gemm,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="requires SM120",
)
@torch.inference_mode()
def test_qwen35_grouped_fused_matches_generic_and_graph():
    import mxfp6

    torch.manual_seed(39)
    experts, hidden, intermediate, rows, topk = 256, 2048, 256, 20, 8
    device = "cuda"
    w1 = torch.randint(
        0,
        256,
        (experts, 2 * intermediate, hidden * 3 // 4),
        device=device,
        dtype=torch.uint8,
    )
    w2 = torch.randint(
        0,
        256,
        (experts, hidden, intermediate * 3 // 4),
        device=device,
        dtype=torch.uint8,
    )
    scales1 = mxfp6.pack_scales(
        torch.full(
            (experts * 2 * intermediate, hidden // 32),
            121,
            device=device,
            dtype=torch.uint8,
        )
    ).view(experts, -1)
    scales2 = mxfp6.pack_scales(
        torch.full(
            (experts * hidden, intermediate // 32),
            121,
            device=device,
            dtype=torch.uint8,
        )
    ).view(experts, -1)
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 0.1
    ids = torch.rand(rows, experts, device=device).argsort(dim=-1)[:, :topk]
    ids = ids.to(torch.int32).contiguous()
    weights = torch.rand(rows, topk, device=device, dtype=torch.float32)
    weights = weights / weights.sum(dim=-1, keepdim=True)

    def generic(hidden_states):
        quantized, logical = mxfp6_sm120_quantize_mxfp8(hidden_states)
        permuted = torch.empty(
            (rows * topk, hidden), device=device, dtype=torch.float8_e4m3fn
        )
        packed, offsets, scale_offsets, inverse = mxfp6_sm120_route(
            permuted, quantized, logical, ids, None, experts
        )
        gate_up = torch.empty(
            (rows * topk, 2 * intermediate), device=device, dtype=torch.bfloat16
        )
        mxfp6_sm120_grouped_gemm(
            gate_up, permuted, packed, w1, scales1, offsets, scale_offsets
        )
        projected = torch.empty(
            (rows * topk, hidden), device=device, dtype=torch.bfloat16
        )
        mxfp6_sm120_silu_grouped_gemm(
            projected, gate_up, w2, scales2, offsets, scale_offsets
        )
        output = torch.empty_like(hidden_states)
        mxfp6_sm120_reduce(output, projected, weights, inverse)
        return output

    shape1, shape2 = mxfp6.qwen35_grouped_workspace_shapes(rows)
    workspace13 = torch.empty(shape1, device=device, dtype=torch.bfloat16)
    workspace2 = torch.empty(shape2, device=device, dtype=torch.bfloat16)
    result = torch.empty_like(x)

    def fused(hidden_states):
        torch.ops.vllm.mxfp6_sm120_qwen35_grouped_moe(
            result,
            hidden_states,
            w1,
            scales1,
            w2,
            scales2,
            weights,
            ids,
            workspace13,
            workspace2,
        )
        return result

    expected = generic(x)
    actual = fused(x)
    torch.cuda.synchronize()
    diff = (actual.float() - expected.float()).abs()
    print(
        "eager max_error",
        diff.max().item(),
        "mean_error",
        diff.mean().item(),
        flush=True,
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.01, rtol=0.05)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused(x)
    x.copy_(torch.randn_like(x) * 0.1)
    expected2 = generic(x)
    graph.replay()
    torch.cuda.synchronize()
    diff2 = (result.float() - expected2.float()).abs()
    print(
        "graph max_error",
        diff2.max().item(),
        "mean_error",
        diff2.mean().item(),
        flush=True,
    )
    torch.testing.assert_close(result.float(), expected2.float(), atol=0.01, rtol=0.05)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="requires SM120",
)
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
@torch.inference_mode()
def test_qwen35_small_batch_fused_matches_generic_and_graph(rows):
    import mxfp6

    from vllm.model_executor.layers.fused_moe.experts.mxfp6_sm120_moe import (
        _qwen35_moe_small_batch,
        _Qwen35MoeSmallBatchState,
        _Qwen35MoeSmallBatchWorkspace,
    )

    torch.manual_seed(234)
    experts, hidden, intermediate, topk = 257, 2048, 256, 8
    device = "cuda"
    w1 = torch.randint(0, 256, (experts, 512, 1536), device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (experts, 2048, 192), device=device, dtype=torch.uint8)
    s1 = mxfp6.pack_scales(
        torch.full((experts * 512, 64), 121, device=device, dtype=torch.uint8)
    ).view(experts, -1)
    s2 = mxfp6.pack_scales(
        torch.full((experts * 2048, 8), 121, device=device, dtype=torch.uint8)
    ).view(experts, -1)
    gate = torch.randn((experts, hidden), device=device, dtype=torch.bfloat16) * 0.01
    padded = 1 << (rows - 1).bit_length()
    routes = padded * (topk + 1)
    workspace = _Qwen35MoeSmallBatchWorkspace(
        padded_hidden_states=torch.zeros(
            (padded, hidden), device=device, dtype=torch.bfloat16
        ),
        quantized=torch.empty((padded, hidden), device=device, dtype=torch.uint8),
        input_scales=torch.empty((padded, 64), device=device, dtype=torch.uint8),
        routed_logits=torch.empty((padded, 256), device=device, dtype=torch.bfloat16),
        topk_weights=torch.empty((padded, topk), device=device, dtype=torch.float32),
        topk_ids=torch.empty((padded, topk), device=device, dtype=torch.int32),
        shared_gate=torch.empty((padded,), device=device, dtype=torch.bfloat16),
        w1_partial=torch.empty(
            (576 if padded == 4 else 288, 64), device=device, dtype=torch.float32
        ),
        activation=torch.empty(
            (routes, intermediate), device=device, dtype=torch.uint8
        ),
        activation_scales=torch.empty((routes, 8), device=device, dtype=torch.uint8),
        w2_partial=(
            torch.empty((256, 9, 16), device=device, dtype=torch.float32)
            if padded == 1
            else None
        ),
        output=torch.empty((padded, hidden), device=device, dtype=torch.bfloat16),
    )
    state = _Qwen35MoeSmallBatchState(gate, w1, s1, w2, s2, {padded: workspace})
    x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.1

    def generic():
        ids = torch.cat(
            (
                workspace.topk_ids[:rows],
                torch.full((rows, 1), 256, device=device, dtype=torch.int32),
            ),
            dim=1,
        )
        weights = torch.cat(
            (
                workspace.topk_weights[:rows],
                workspace.shared_gate[:rows, None].float().sigmoid(),
            ),
            dim=1,
        )
        quantized, logical = mxfp6_sm120_quantize_mxfp8(x)
        permuted = torch.empty(
            (rows * 9, hidden), device=device, dtype=torch.float8_e4m3fn
        )
        packed, offsets, scale_offsets, inverse = mxfp6_sm120_route(
            permuted, quantized, logical, ids, None, experts
        )
        gate_up = torch.empty(
            (rows * 9, intermediate * 2), device=device, dtype=torch.bfloat16
        )
        mxfp6_sm120_grouped_gemm(
            gate_up, permuted, packed, w1, s1, offsets, scale_offsets
        )
        projected = torch.empty((rows * 9, hidden), device=device, dtype=torch.bfloat16)
        mxfp6_sm120_silu_grouped_gemm(
            projected, gate_up, w2, s2, offsets, scale_offsets
        )
        output = torch.empty_like(x)
        mxfp6_sm120_reduce(output, projected, weights, inverse)
        return output

    actual = _qwen35_moe_small_batch(state, x)
    expected = generic()
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.01, rtol=0.05)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _qwen35_moe_small_batch(state, x)
    x.copy_(torch.randn_like(x) * 0.1)
    graph.replay()
    expected = generic()
    torch.testing.assert_close(captured.float(), expected.float(), atol=0.01, rtol=0.05)
