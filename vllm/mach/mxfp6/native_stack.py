# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the matching CUDA extension stack before loading native libraries."""

from importlib import metadata

import torch

_STACKS: dict[str, dict[str, str | tuple[str, ...]]] = {
    "0.6.18": {
        "torch": "2.13.0+cu130",
        "mxfp6-sm120": "0.2.1",
        "vllm-mach-ar-norm": "0.1.0a1",
        "vllm-mach-owner-prefill": "0.1.0a1",
        "vllm-mach-lossless-prefill": "0.1.0a4",
    },
    "0.7.3": {
        "torch": "2.14.0+cu130",
        "mxfp6-sm120": ("0.3.1", "0.3.2"),
        "vllm-mach-ar-norm": "0.2.0",
        "vllm-mach-owner-prefill": "0.2.0",
        "vllm-mach-lossless-prefill": "0.2.0",
    },
}


def verify_native_stack(feature: str, extension: str, *, needs_mxfp6: bool) -> None:
    try:
        flashinfer = metadata.version("flashinfer-python").split("+", 1)[0]
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"{feature} requires flashinfer-python==0.6.18 or ==0.7.3"
        ) from exc
    stack = _STACKS.get(flashinfer)
    if stack is None:
        raise RuntimeError(f"{feature} does not support FlashInfer {flashinfer}")
    if torch.__version__ != stack["torch"]:
        raise RuntimeError(
            f"{feature} requires Torch {stack['torch']} with FlashInfer "
            f"{flashinfer}; found {torch.__version__}"
        )
    packages = ("mxfp6-sm120", extension) if needs_mxfp6 else (extension,)
    for package in packages:
        expected = stack[package]
        allowed = expected if isinstance(expected, tuple) else (expected,)
        requirement = " or ".join(f"{package}=={value}" for value in allowed)
        try:
            version = metadata.version(package).split("+", 1)[0]
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"{feature} requires {requirement}") from exc
        if version not in allowed:
            raise RuntimeError(f"{feature} requires {requirement}; found {version}")
