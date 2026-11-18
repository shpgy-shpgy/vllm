# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect

import pytest

from vllm.mach.mxfp6 import two_b_ordered_gdn as ordered
from vllm.mach.mxfp6.two_b_mixed_gdn import _clone_core
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn


def test_mixed_decode_clone_preserves_current_core_signature():
    core = gdn.QwenGatedDeltaNetAttention._forward_core
    clone = _clone_core(core, dict(gdn.__dict__, _mach_mixed_decode=lambda *args: None))
    assert inspect.signature(clone) == inspect.signature(core)


@pytest.mark.parametrize("mixed", [False, True])
def test_ordered_gdn_wrappers_accept_current_core_call(monkeypatch, mixed):
    """The custom op passes hidden_states by keyword to the installed wrapper."""
    layer = gdn.QwenGatedDeltaNetAttention
    monkeypatch.setenv("VLLM_MACH_MXFP8_2B_GDN_MIXED", str(int(mixed)))
    for name in ("_forward_core", "_forward_core_decode_non_spec"):
        monkeypatch.setattr(layer, name, getattr(layer, name))
    for name in ("_two_b_gdn_ordered_installed", "_mach_2b_mixed_gdn_installed"):
        monkeypatch.setattr(layer, name, False, raising=False)
    for name in ("_ORIG_CORE", "_ORIG_DECODE", "GDN_SHA", "FLA_SHA"):
        monkeypatch.setattr(ordered, name, getattr(ordered, name))

    ordered._register_gdn()
    signature = inspect.signature(layer._forward_core, follow_wrapped=False)
    signature.bind(object(), None, None, None, None, hidden_states=None)
