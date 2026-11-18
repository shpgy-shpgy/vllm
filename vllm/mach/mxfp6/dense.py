# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bridge the GDN producer to vLLM's native SM120 linear kernel."""

import importlib

from vllm.model_executor.kernels.linear.mxfp6.sm120 import Sm120Mxfp6LinearKernel


def _import_mxfp6():
    return importlib.import_module("mxfp6")


def is_native_linear(layer) -> bool:
    scheme = getattr(layer, "scheme", None)
    return isinstance(getattr(scheme, "ocp_mx_linear", None), Sm120Mxfp6LinearKernel)
