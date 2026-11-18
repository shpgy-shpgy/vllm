# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream-local workspaces for the optional native SM120 MXFP8 GEMM."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import cache

import torch

_CONFIG = (-1, 1, 1, 0)
_LOCK = threading.RLock()


@dataclass
class _Entry:
    workspace: torch.Tensor | None
    # Keep the stream alive for as long as its workspace can be reused.
    stream: torch.cuda.Stream


_WORKSPACES: dict[tuple[int, int, int, int, int, bool], _Entry] = {}
_CAPTURE_HITS = 0
_CAPTURE_MISSES = 0


@cache
def supported() -> bool:
    """Check the actual operator ABI, since several builds share one version."""
    try:
        gemm = str(torch.ops.mxfp8_sm120.gemm.default._schema)
        allocator = str(torch.ops.mxfp8_sm120.allocate_workspace.default._schema)
    except AttributeError:
        return False
    return all(
        item in gemm
        for item in (
            "Tensor a",
            "Tensor b",
            "Tensor sa",
            "Tensor sb",
            "Tensor? workspace",
            "int tactic",
            "int splits",
            "int swizzle",
            "int sms",
            "bool use_pdl",
        )
    ) and all(
        item in allocator
        for item in ("Tensor a", "Tensor b", "Tensor sa", "Tensor sb", "Tensor out")
    )


def gemm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Run GEMM using a workspace prepared for this CUDA stream and shape."""
    global _CAPTURE_HITS, _CAPTURE_MISSES
    m, k = map(int, activation.shape)
    n = int(weight.shape[0])
    device = activation.device.index
    assert device is not None
    stream = torch.cuda.current_stream(device)
    key = (device, int(stream.cuda_stream), m, n, k, use_pdl)
    capturing = torch.cuda.is_current_stream_capturing()
    with _LOCK:
        entry = _WORKSPACES.get(key)
        if entry is None:
            if capturing:
                _CAPTURE_MISSES += 1
                raise RuntimeError(
                    "mxfp6-sm120 native workspace was not warmed for this "
                    "CUDA stream and shape before graph capture"
                )
            out = torch.empty((m, n), dtype=torch.bfloat16, device=activation.device)
            workspace = torch.ops.mxfp8_sm120.allocate_workspace(
                activation, weight, activation_scale, weight_scale, out, *_CONFIG
            )
            entry = _Entry(workspace, stream)
            _WORKSPACES[key] = entry
        else:
            if capturing:
                _CAPTURE_HITS += 1
            out = torch.empty((m, n), dtype=torch.bfloat16, device=activation.device)

    torch.ops.mxfp8_sm120.gemm(
        activation,
        weight,
        activation_scale,
        weight_scale,
        out,
        entry.workspace,
        *_CONFIG,
        use_pdl,
    )
    return out


def workspace_stats() -> dict[str, int]:
    """Report host-side capture calls and retained workspace bytes."""
    with _LOCK:
        return {
            "entries": len(_WORKSPACES),
            "capture_hits": _CAPTURE_HITS,
            "capture_misses": _CAPTURE_MISSES,
            "bytes": sum(
                entry.workspace.numel() * entry.workspace.element_size()
                for entry in _WORKSPACES.values()
                if entry.workspace is not None
            ),
        }


@torch.inference_mode()
def warmup_stream(model: torch.nn.Module, token_sizes: list[int]) -> None:
    """Prepare the exact capture stream and shapes before graph capture."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    if not supported():
        return
    min_rows = (
        1
        if any(
            getattr(layer, "mxfp8_backend", None) == "qwen35-08b-native"
            for layer in model.modules()
        )
        else 17
    )
    sizes = sorted({size for size in token_sizes if size >= min_rows})
    problems = {}
    for layer in model.modules():
        weight = getattr(layer, "mxfp6_sm120_mxfp8_weight_values", None)
        scale = getattr(layer, "mxfp6_sm120_mxfp8_weight_scales", None)
        if weight is not None and scale is not None and weight.is_cuda:
            problems.setdefault((weight.device, *weight.shape), (weight, scale))
    for weight, scale in problems.values():
        for m in sizes:
            x = torch.zeros(
                (m, weight.shape[1]), device=weight.device, dtype=torch.bfloat16
            )
            activation, activation_scale = mxfp8_e4m3_quantize(
                x, is_sf_swizzled_layout=True
            )
            assert gemm(activation, weight, activation_scale, scale) is not None
    if sizes and problems:
        torch.cuda.synchronize()
