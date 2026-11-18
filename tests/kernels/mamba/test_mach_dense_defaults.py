# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.fixture
def dense_auto_config(monkeypatch):
    from vllm import envs
    from vllm.config import CompilationMode
    from vllm.mach.mxfp6 import dense_defaults as warmup

    for name in (
        *warmup.DENSE_FLAGS,
        "VLLM_MACH_DENSE_AUTO",
        "VLLM_USE_BREAKABLE_CUDAGRAPH",
        "VLLM_QWEN3_5_FP16_SSM",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(envs, "_mach_dense_defaults", False)
    monkeypatch.setattr(envs, "_mach_dense_fp16_defaults", False)
    monkeypatch.setattr(envs, "_mach_dense_bf16_defaults", False)
    monkeypatch.setattr(envs, "_mach_dense_bf16_gdn_defaults", False)
    monkeypatch.setattr(warmup, "find_spec", lambda _: object())
    monkeypatch.setattr(warmup.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(warmup.current_platform, "is_device_capability", lambda _: True)
    ns = SimpleNamespace
    return ns(
        model_config=ns(
            dtype=torch.bfloat16,
            enforce_eager=False,
            hf_text_config=ns(
                model_type="qwen3_5_text",
                hidden_size=5120,
                num_hidden_layers=64,
                linear_num_key_heads=16,
                linear_num_value_heads=48,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        parallel_config=ns(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            use_sequence_parallel_moe=False,
            use_ubatching=False,
        ),
        quant_config=ns(
            get_name=lambda: "quark",
            quant_config={
                "global_quant_config": {
                    "weight": {"dtype": "fp6_e3m2"},
                    "input_tensors": {"dtype": "fp8_e4m3"},
                }
            },
        ),
        cache_config=ns(
            mamba_ssm_cache_dtype="float32",
            mamba_cache_dtype="auto",
            enable_prefix_caching=False,
            mamba_cache_mode="none",
            use_replayssm=False,
        ),
        compilation_config=ns(
            backend="inductor",
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=None,
            cudagraph_capture_sizes=[1, 4, 32],
        ),
        profiler_config=ns(profiler=None),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        use_v2_model_runner=True,
        additional_config={},
    )


@pytest.mark.parametrize("state_dtype", ["float32", "float16"])
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_dense_auto_selects_bundle_without_exporting_environment(
    dense_auto_config, state_dtype, prefix_caching
):
    import os

    from vllm import envs
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.mach.mxfp6 import dense_defaults as warmup

    before = dict(os.environ)
    dense_auto_config.cache_config.mamba_ssm_cache_dtype = state_dtype
    dense_auto_config.cache_config.enable_prefix_caching = prefix_caching
    cache_mode = "align" if prefix_caching else "none"
    dense_auto_config.cache_config.mamba_cache_mode = cache_mode
    warmup.configure_dense_defaults(dense_auto_config)
    assert dense_auto_config.cache_config.enable_prefix_caching == prefix_caching
    assert dense_auto_config.cache_config.mamba_cache_mode == cache_mode
    assert dense_auto_config.cache_config.mamba_ssm_cache_dtype == state_dtype
    assert (state_dtype == "float16") == envs.VLLM_QWEN3_5_FP16_SSM
    assert dense_auto_config.compilation_config.mode == CompilationMode.NONE
    assert (
        dense_auto_config.compilation_config.cudagraph_mode
        == CUDAGraphMode.FULL_DECODE_ONLY
    )
    assert dense_auto_config.compilation_config.cudagraph_capture_sizes == [1, 4, 32]
    for name in warmup.DENSE_FLAGS:
        assert getattr(envs, name) in (True, "1")
    from vllm.mach.mxfp6.gdn_decode import enabled

    assert enabled("PERSISTENT") and enabled("BA_OVERLAP")
    assert dict(os.environ) == before
    envs.set_mach_dense_defaults(False)
    warmup.activate_dense_defaults(dense_auto_config)
    assert envs.VLLM_MACH_GDN_PERSISTENT
    assert (state_dtype == "float16") == envs.VLLM_QWEN3_5_FP16_SSM
    warmup.activate_dense_defaults(SimpleNamespace(additional_config={}))
    assert not envs.VLLM_MACH_GDN_PERSISTENT
    assert not envs.VLLM_QWEN3_5_FP16_SSM


@pytest.mark.parametrize("state_dtype", ["float32", "float16"])
def test_dense_auto_refreshes_cached_worker_defaults(dense_auto_config, state_dtype):
    from vllm import envs
    from vllm.mach.mxfp6 import dense_defaults as warmup

    dense_auto_config.cache_config.mamba_ssm_cache_dtype = state_dtype
    envs.enable_envs_cache()
    try:
        assert not envs.VLLM_MACH_GDN_PERSISTENT
        warmup.configure_dense_defaults(dense_auto_config)
        assert envs.VLLM_MACH_GDN_PERSISTENT
        assert (state_dtype == "float16") == envs.VLLM_QWEN3_5_FP16_SSM
        warmup.activate_dense_defaults(SimpleNamespace(additional_config={}))
        assert not envs.VLLM_MACH_GDN_PERSISTENT
        assert not envs.VLLM_QWEN3_5_FP16_SSM
    finally:
        envs.disable_envs_cache()


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_dense_auto_bf16_keeps_stock_gdn(
    monkeypatch, dense_auto_config, prefix_caching
):
    """BF16 enables the compatible bundle without selecting FP16/FP32 GDN kernels."""
    from vllm import envs
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.mach.mxfp6 import dense_defaults as warmup

    config = dense_auto_config
    config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    config.cache_config.enable_prefix_caching = prefix_caching
    config.cache_config.mamba_cache_mode = "align" if prefix_caching else "none"
    monkeypatch.setattr(
        warmup, "find_spec", lambda name: None if name == "vllm_mach_gdn" else object()
    )
    monkeypatch.setattr(warmup, "_dense_bf16_gdn_wheel_available", lambda: False)
    warmup.configure_dense_defaults(config)

    assert config.additional_config["mach_dense_auto"] is True
    assert config.cache_config.mamba_ssm_cache_dtype == "bfloat16"
    assert config.compilation_config.mode == CompilationMode.NONE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    assert not envs.VLLM_MACH_GDN_PERSISTENT
    assert not envs.VLLM_MACH_GDN_BA_OVERLAP
    assert envs.VLLM_MACH_FUSED_GDN_QUANT == "0"
    assert envs.VLLM_MACH_FUSED_SWIGLU_QUANT == "1"
    assert envs.VLLM_MACH_FUSED_AR_QUANT == "1"
    assert envs.VLLM_SM120_OWNER_PREFILL
    assert envs.VLLM_SM120_LOSSLESS_PREFILL

    envs.set_mach_dense_defaults(False)
    warmup.activate_dense_defaults(config)
    assert not envs.VLLM_MACH_GDN_PERSISTENT
    assert envs.VLLM_SM120_OWNER_PREFILL
    envs.set_mach_dense_defaults(False)


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_dense_auto_bf16_enables_gdn_with_matching_wheel(
    monkeypatch, dense_auto_config, prefix_caching
):
    from vllm import envs
    from vllm.mach.mxfp6 import dense_defaults as warmup

    config = dense_auto_config
    config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    config.cache_config.enable_prefix_caching = prefix_caching
    config.cache_config.mamba_cache_mode = "align" if prefix_caching else "none"
    monkeypatch.setattr(warmup, "_dense_bf16_gdn_wheel_available", lambda: True)
    warmup.configure_dense_defaults(config)
    assert config.additional_config["mach_dense_auto"] is True
    assert config.additional_config["mach_dense_bf16_gdn"] is True
    assert envs.VLLM_MACH_GDN_PERSISTENT
    assert envs.VLLM_MACH_GDN_BA_OVERLAP
    assert envs.VLLM_MACH_FUSED_GDN_QUANT == "1"
    envs.set_mach_dense_defaults(False)
    warmup.activate_dense_defaults(config)
    assert envs.VLLM_MACH_GDN_PERSISTENT
    assert envs.VLLM_MACH_GDN_BA_OVERLAP
    assert envs.VLLM_MACH_FUSED_GDN_QUANT == "1"
    envs.set_mach_dense_defaults(False)


def test_dense_bf16_gdn_worker_defaults_refresh_env_cache(
    monkeypatch, dense_auto_config
):
    from vllm import envs
    from vllm.mach.mxfp6 import dense_defaults as warmup

    config = dense_auto_config
    config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    monkeypatch.setattr(warmup, "_dense_bf16_gdn_wheel_available", lambda: True)
    envs.enable_envs_cache()
    try:
        assert not envs.VLLM_MACH_GDN_PERSISTENT
        warmup.configure_dense_defaults(config)
        assert envs.VLLM_MACH_GDN_PERSISTENT
        assert envs.VLLM_MACH_GDN_BA_OVERLAP
        assert envs.VLLM_MACH_FUSED_GDN_QUANT == "1"
        warmup.activate_dense_defaults(SimpleNamespace(additional_config={}))
        assert not envs.VLLM_MACH_GDN_PERSISTENT
        assert not envs.VLLM_MACH_GDN_BA_OVERLAP
        assert envs.VLLM_MACH_FUSED_GDN_QUANT == "0"
    finally:
        envs.disable_envs_cache()


@pytest.mark.parametrize(
    "wheel_state", ["old", "wrong_digest", "wrong_geometry", "valid"]
)
def test_dense_bf16_gdn_wheel_admission(monkeypatch, wheel_state):
    import sys

    from vllm.mach.mxfp6 import dense_defaults as warmup
    from vllm.mach.mxfp6.gdn import persistent

    geometry = [5120, 48, 5120, 8, 24, 128, 4, 3, 17]
    manifest = {
        "bf16_kernel_sha256": "expected",
        "entries": [{"geometry": geometry}],
    }
    if wheel_state == "old":
        manifest.pop("bf16_kernel_sha256")
    elif wheel_state == "wrong_digest":
        manifest["bf16_kernel_sha256"] = "other"
    elif wheel_state == "wrong_geometry":
        manifest["entries"] = [{"geometry": [2048, 32, 4096, 8, 16, 128, 4, 3, 17]}]
    monkeypatch.setitem(
        sys.modules, "vllm_mach_gdn", SimpleNamespace(validate=lambda: manifest)
    )
    monkeypatch.setattr(persistent, "_bf16_kernel_digest", lambda: "expected")
    assert warmup._dense_bf16_gdn_wheel_available() == (wheel_state == "valid")


@pytest.mark.parametrize(
    "flag",
    [
        "VLLM_MACH_DENSE_AUTO",
        "VLLM_QWEN3_5_FUSED_AR_NORM",
        "VLLM_MACH_GDN_PERSISTENT",
        "VLLM_MACH_GDN_BA_OVERLAP",
        "VLLM_MACH_FUSED_SWIGLU_QUANT",
        "VLLM_MACH_FUSED_GDN_QUANT",
        "VLLM_MACH_FUSED_AR_QUANT",
        "VLLM_SM120_OWNER_PREFILL",
        "VLLM_SM120_LOSSLESS_PREFILL",
    ],
)
def test_dense_auto_respects_explicit_disable(monkeypatch, dense_auto_config, flag):
    from vllm import envs
    from vllm.config import CompilationMode
    from vllm.mach.mxfp6.dense_defaults import configure_dense_defaults

    monkeypatch.setenv(flag, "0")
    configure_dense_defaults(dense_auto_config)
    assert dense_auto_config.additional_config == {}
    assert dense_auto_config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert envs.mach_dense_default() == "0"


@pytest.mark.parametrize(
    "parent,name,value",
    [
        ("cache_config", "enable_prefix_caching", True),
        ("cache_config", "mamba_cache_mode", "all"),
        ("cache_config", "use_replayssm", True),
        ("parallel_config", "tensor_parallel_size", 1),
        ("model_config", "enforce_eager", True),
        (None, "speculative_config", object()),
        (None, "lora_config", object()),
        (None, "use_v2_model_runner", False),
    ],
)
def test_dense_auto_rejects_unvalidated_config(dense_auto_config, parent, name, value):
    from vllm.config import CompilationMode
    from vllm.mach.mxfp6.dense_defaults import configure_dense_defaults

    obj = getattr(dense_auto_config, parent) if parent else dense_auto_config
    setattr(obj, name, value)
    configure_dense_defaults(dense_auto_config)
    assert dense_auto_config.additional_config == {}
    assert dense_auto_config.compilation_config.mode == CompilationMode.VLLM_COMPILE


def test_dense_auto_fp16_respects_explicit_disable(monkeypatch, dense_auto_config):
    from vllm import envs
    from vllm.config import CompilationMode
    from vllm.mach.mxfp6.dense_defaults import configure_dense_defaults

    dense_auto_config.cache_config.mamba_ssm_cache_dtype = "float16"
    monkeypatch.setenv("VLLM_QWEN3_5_FP16_SSM", "0")
    configure_dense_defaults(dense_auto_config)
    assert dense_auto_config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert dense_auto_config.cache_config.mamba_ssm_cache_dtype == "float16"
    assert not envs.VLLM_QWEN3_5_FP16_SSM
    assert not envs.VLLM_MACH_GDN_PERSISTENT


def test_dense_auto_missing_wheel_preserves_compile(monkeypatch, dense_auto_config):
    from vllm.config import CompilationMode
    from vllm.mach.mxfp6 import dense_defaults as warmup

    monkeypatch.setattr(warmup, "find_spec", lambda _: None)
    warmup.configure_dense_defaults(dense_auto_config)
    assert dense_auto_config.additional_config == {}
    assert dense_auto_config.compilation_config.mode == CompilationMode.VLLM_COMPILE


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("hidden,heads", [(5120, 48), (2048, 32), (2560, 32)])
@pytest.mark.parametrize("speculative", [False, True])
def test_fp16_ssm_admission_is_opt_in_and_geometry_limited(
    monkeypatch, enabled, hidden, heads, speculative
):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    monkeypatch.setenv("VLLM_QWEN3_5_FP16_SSM", str(int(enabled)))
    monkeypatch.setattr(gdn.current_platform, "has_device_capability", lambda _: True)
    monkeypatch.setattr(
        torch.ops, "_C", SimpleNamespace(fused_gdn_decode_post_conv_mtp=object())
    )
    layer: Any = SimpleNamespace(
        get_state_dtype=lambda: (torch.bfloat16, torch.float16),
        _is_sm120=True,
        tp_size=2,
        hidden_size=hidden,
        num_v_heads=heads,
        num_k_heads=16,
        head_k_dim=128,
        head_v_dim=128,
        enable_packed_recurrent_decode=True,
        gqa_interleaved_layout=False,
        norm=SimpleNamespace(activation="silu"),
    )
    config: Any = SimpleNamespace(
        speculative_config=object() if speculative else None,
        lora_config=None,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    reason = gdn.QwenGatedDeltaNetAttention._fused_gdn_decode_unsupported_reason(
        layer, config
    )
    assert (reason is None) == (enabled and hidden in (5120, 2048) and not speculative)
