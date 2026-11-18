# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the upstream producer contract, not just dequantized tolerances."""

import pytest
import torch

from vllm.mach.mxfp6.swiglu_quant import quantize
from vllm.platforms import current_platform


def test_rejects_unsupported_layout():
    with pytest.raises(ValueError):
        quantize(torch.empty((4, 18432), dtype=torch.bfloat16))


def _producer(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120 E8M0 instructions",
)
@pytest.mark.parametrize(
    "rows,width", [(1, 7168), (129, 7168), (1, 12288), (16, 12288), (32, 18432)]
)
@torch.inference_mode()
def test_compiled_producer_bytes_and_graph_replay(rows, width):
    """Match compiled SiLU/mul + FlashInfer, including changing graph inputs."""
    from flashinfer import mxfp8_quantize

    torch.manual_seed(812)
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    producer = torch.compile(_producer, fullgraph=True)
    producer(x)
    quantize(x)
    k = width // 2
    row = torch.arange(rows, device="cuda")[:, None]
    group = torch.arange(k // 32, device="cuda")[None, :]
    offsets = (
        ((row // 128 * ((k // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
        + row % 128 // 32
    ) * 4 + group % 4
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quantize(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        values, scales = quantize(x)
        consumed = values.float().sum(dim=1)
    for magnitude in (0.0, 0.01, 1.0, 10.0):
        x.normal_().mul_(magnitude)
        x[:, :32] = 0
        graph.replay()
        expected, sf = mxfp8_quantize(producer(x), is_sf_swizzled_layout=True)
        assert torch.equal(values.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales.flatten()[offsets], sf.flatten()[offsets])
        torch.testing.assert_close(
            consumed, expected.float().sum(dim=1), rtol=0, atol=0
        )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(120),
    reason="Requires SM120 MXFP8",
)
@pytest.mark.parametrize("rows", [1, 129])
@pytest.mark.parametrize("tanh", [False, True])
@torch.inference_mode()
def test_vision_bias_gelu_quant_preserves_bf16_boundaries(rows, tanh):
    from flashinfer import mxfp8_quantize

    from vllm.mach.mxfp6.qwen35_08b_kernels import bias_gelu_quant

    torch.manual_seed(42)
    width = 3072
    x = torch.randn(rows, 1, width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        bias_gelu_quant(x, bias, tanh=tanh)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        values, scales, _ = bias_gelu_quant(x, bias, tanh=tanh)
    row = torch.arange(rows, device="cuda")[:, None]
    group = torch.arange(width // 32, device="cuda")[None, :]
    offsets = (
        ((row // 128 * ((width // 32 + 3) // 4) + group // 4) * 32 + row % 32) * 4
        + row % 128 // 32
    ) * 4 + group % 4
    for magnitude in (0.0, 0.01, 1.0, 10.0):
        x.normal_().mul_(magnitude)
        graph.replay()
        y = torch.nn.functional.gelu(x + bias, approximate="tanh" if tanh else "none")
        expected, sf = mxfp8_quantize(
            y.reshape(rows, width), is_sf_swizzled_layout=True
        )
        assert torch.equal(values.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales.flatten()[offsets], sf.flatten()[offsets])
