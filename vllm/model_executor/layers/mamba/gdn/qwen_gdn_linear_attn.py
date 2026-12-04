# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3-Next/Qwen3.5 model."""

import functools
import inspect
import itertools
import os
from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import torch
from einops import rearrange
from torch import nn
from transformers import Qwen3NextConfig

from vllm import _custom_ops as ops
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    divide,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp, PluggableLayer
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_prefill_checkpoint_alignment,
    get_mamba_prefill_checkpoint_grid,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
    zero_uninitialized_states,
)
from vllm.model_executor.layers.mamba.ops.hip_gdn_chunk import (
    chunk_gdn_hip_fwd,
    is_hip_gdn_available,
    is_hip_gdn_supported,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import (
    scatter_states,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.inc import INCConfig
from vllm.model_executor.layers.utils import cuda_unquantized_gemm
from vllm.model_executor.model_loader.weight_utils import (
    sharded_weight_loader,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops import (
    fused_causal_conv1d_post_conv_prep,
    fused_post_conv_prep,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.third_party.flash_linear_attention.ops.chunk import l2norm_fwd
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
    fused_gdn_decode_post_conv_mtp_triton,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import execute_in_parallel
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    aux_stream,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import (
    FLASHINFER_GDN_CHECKPOINT_ALIGNMENT,
    GDNAttentionMetadata,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

# Optional ROCm AITER Triton kernels for the GDN decode path.
# Availability is checked centrally via rocm_aiter_ops; the actual function
# references are imported here so that they can be called without per-call
# import overhead.
GDN_AITER_TRITON_AVAILABLE = (
    rocm_aiter_ops.are_gdn_triton_kernels_available()
    or rocm_aiter_ops.are_rdna_gdn_triton_kernels_available()
)

if GDN_AITER_TRITON_AVAILABLE:
    from aiter.ops.triton.causal_conv1d_update_single_token import (
        fused_reshape_causal_conv1d_update_single_token as gdn_aiter_fused_reshape_causal_conv1d_update_single_token,  # noqa: E501
    )
    from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
        fused_rearrange_sigmoid_gated_delta_rule as gdn_aiter_fused_rearrange_sigmoid_gated_delta_rule,  # noqa: E501
    )

logger = init_logger(__name__)

MAX_FUSED_GDN_MTP_TOKENS = 9  # kMaxMtpTokens in fused_gdn_decode_kernel.cu
# Below this conservative threshold, overlap in_proj_ba with in_proj_qkvz on the aux
# stream. On GB300, across Qwen3.5/3.8 shapes, quant formats and TP 1-8, the first
# regression was at 272 tokens (27B BF16 TP8).
_BA_PROJ_OVERLAP_MAX_TOKENS = 256
FUSED_GDN_STATE_DTYPES = (torch.float32, torch.bfloat16)
_FLASHINFER_GDN_MTP_POOL_SIGNATURE: tuple | None = None


def _reset_flashinfer_gdn_mtp_pool_cache() -> bool:
    """Drop CuTe MTP launchers after vLLM replaces the state pool.

    vLLM first binds a small profiling pool and later binds the final pool.
    FlashInfer 0.6.x keys its non-contiguous MTP launcher cache by strides,
    but the CuTe input descriptor also captures the pool extent. The two
    pools have the same page stride, so a cache hit can reuse a launcher with
    the profiling extent and make the first full CUDA-graph capture fall back
    to FLA.
    """
    try:
        from flashinfer.gdn_kernels import gdn_decode_mtp
    except Exception:
        return False

    cleared = False
    for name in ("_get_compiled_mtp_kernel", "_get_compiled_mtp_kernel_inline"):
        cache_clear = getattr(getattr(gdn_decode_mtp, name, None), "cache_clear", None)
        if cache_clear is not None:
            cache_clear()
            cleared = True
    return cleared


@functools.cache
def _get_flashinfer_gdn_decode_ops():
    """Return FlashInfer's fused GDN decode entry points when available.

    Keep this import lazy: FlashInfer is optional for vLLM, and importing its
    experimental GDN package at module import time would make the regular FLA
    path depend on the optional CUDA installation.
    """
    try:
        from flashinfer import (
            gdn_fused_decode_step,
            gdn_fused_decode_step_supported,
        )
    except Exception:
        return None, None
    return gdn_fused_decode_step, gdn_fused_decode_step_supported


@functools.cache
def _get_flashinfer_gdn_mtp_op():
    """Return FlashInfer's optimized GDN MTP entry point when available."""
    try:
        from flashinfer.gdn_decode import gated_delta_rule_mtp
    except Exception:
        return None
    return gated_delta_rule_mtp


# TODO(arpera): remove ``_is_libs_cu13_install_intact`` and its caller in
# ``_resolve_gdn_prefill_backend`` once the upstream packaging bug is
# fixed and the broken wheels are yanked / superseded on PyPI:
#   https://github.com/NVIDIA/cutlass/issues/3170
#   https://github.com/NVIDIA/cutlass/issues/3259
@functools.cache
def _is_libs_cu13_install_intact() -> bool:
    """Check that the installed CUDA 13 CUTLASS DSL files match RECORD."""
    import hashlib
    import importlib.metadata

    import pybase64 as base64

    try:
        dist = importlib.metadata.distribution("nvidia-cutlass-dsl-libs-cu13")
    except importlib.metadata.PackageNotFoundError:
        return False

    files = dist.files
    if not files:
        return False

    for pkg_path in files:
        file_hash = pkg_path.hash
        if file_hash is None or not file_hash.value:
            continue
        if file_hash.mode != "sha256":
            continue
        try:
            with open(pkg_path.locate(), "rb") as f:
                digest = hashlib.sha256(f.read()).digest()
        except OSError:
            return False
        actual = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        if actual != file_hash.value:
            return False

    return True


def supports_fused_mtp_decode() -> bool:
    """ROCm runs the Triton port; elsewhere the CUDA op must be built."""
    return current_platform.is_rocm() or hasattr(
        torch.ops._C, "fused_gdn_decode_post_conv_mtp"
    )


def fused_mtp_decode_impl() -> Callable[..., torch.Tensor]:
    if current_platform.is_rocm():
        return fused_gdn_decode_post_conv_mtp_triton
    return ops.fused_gdn_decode_post_conv_mtp


def xpu_gdn_kernel_available() -> bool:
    """Whether vllm-xpu-kernels was built with the fused SYCL GDN op."""
    return hasattr(torch.ops._xpu_C, "gdn_attention")


def _aiter_flydsl_unsupported_reasons(
    vllm_config: VllmConfig, head_k_dim: int | None, head_v_dim: int | None
) -> list[str]:
    """Every reason the AITER FlyDSL GDN prefill kernels cannot serve this
    model, or an empty list if they can."""
    reasons = []
    if head_k_dim != 128 or head_v_dim != 128:
        reasons.append(
            f"linear head dims are K={head_k_dim} V={head_v_dim}; "
            "FlyDSL requires 128/128"
        )
    dtype = vllm_config.model_config.dtype
    if dtype != torch.bfloat16:
        reasons.append(f"model dtype is {dtype}; FlyDSL requires bfloat16")
    return reasons


def _hip_gdn_unsupported_reasons(
    vllm_config: VllmConfig, head_k_dim: int | None, head_v_dim: int | None
) -> list[str]:
    """Every reason the HIP GDN prefill kernel cannot serve this model, or an
    empty list if it can."""
    reasons = []
    if head_k_dim != 128 or head_v_dim != 128:
        reasons.append(
            f"linear head dims are K={head_k_dim} V={head_v_dim}; "
            "the HIP kernel requires 128/128"
        )
    dtype = vllm_config.model_config.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        reasons.append(
            f"model dtype is {dtype}; the HIP kernel requires bfloat16 or float16"
        )
    return reasons


def _resolve_gdn_prefill_backend(
    vllm_config: VllmConfig,
) -> tuple[
    str, Literal["triton", "flashinfer", "cutedsl", "aiter_flydsl", "sycl", "hip"]
]:
    """Resolve GDN prefill backend.

    The SYCL kernel is chosen when ``requested in ["sycl", "auto"]``, the
    platform is XPU and ``_xpu_C::gdn_attention`` is built. Unlike the other
    backends it is a fused whole-layer op, so selecting it also replaces the
    conv1d and decode kernels, not just prefill.

    FlashInfer's GDN prefill kernel is chosen when:
    * ``requested in ["flashinfer", "auto"]``;
    * ``platform == cuda``;
    * one of the following:
      - Hopper (SM90) — no further constraints;
      - Blackwell (SM10.x/SM12.x) with ``head_k_dim == 128``,
        ``cuda_runtime >= 13``, and an intact
        ``nvidia-cutlass-dsl-libs-cu13`` install.

    In-tree CuteDSL GDN prefill kernel is chosen when:
    * "cutedsl" is requested; (opt-in only)
    * Blackwell (SM10.x or SM11.x) with ``head_k_dim == 128``,
      ``cuda_runtime >= 13``;

    AITER FlyDSL GDN prefill kernels are chosen when:
    * "aiter_flydsl" is requested, or "auto" is requested on gfx942/gfx950;
    * ROCm AITER exposes the optimized VK prefill API and FlyDSL kernels;
    * the model uses BF16 activations with ``head_k_dim == head_v_dim == 128``.

    The HIP GDN prefill kernel is chosen when:
    * "hip" is requested on RDNA3.5 (gfx1150-gfx1153), or "auto" on gfx1151;
    * the build includes ``_rocm_C.rdna35_gdn_chunked``;
    * the model uses BF16 or FP16 activations with
      ``head_k_dim == head_v_dim == 128``.
    """
    additional_config = vllm_config.additional_config
    backend_cfg = (
        additional_config.get("gdn_prefill_backend", "auto")
        if isinstance(additional_config, dict)
        else "auto"
    )
    backend = str(backend_cfg).strip().lower()

    if backend == "sycl" and not current_platform.is_xpu():
        raise ValueError("GDN prefill backend 'sycl' is only supported on XPU.")

    if current_platform.is_xpu():
        if backend in ("auto", "sycl") and xpu_gdn_kernel_available():
            return backend, "sycl"
        if backend == "sycl":
            raise ValueError(
                "GDN prefill backend 'sycl' was requested but "
                "torch.ops._xpu_C.gdn_attention is not available. Rebuild "
                "vllm-xpu-kernels with VLLM_GDN_ENABLED."
            )
        return backend, "triton"

    head_k_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
    )
    head_v_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_value_head_dim", None
    )

    if current_platform.is_rocm():
        if backend == "aiter_flydsl":
            if not rocm_aiter_ops.is_gdn_flydsl_prefill_available():
                raise RuntimeError(
                    "GDN prefill backend 'aiter_flydsl' was requested but the "
                    "AITER FlyDSL prefill kernels are not importable. Check "
                    "that VLLM_ROCM_USE_AITER=1, that this is a CDNA 3 or "
                    "newer GPU, and that the installed AITER exports them."
                )
            reasons = _aiter_flydsl_unsupported_reasons(
                vllm_config, head_k_dim, head_v_dim
            )
            if reasons:
                logger.warning_once(
                    "GDN prefill backend 'aiter_flydsl' was requested but %s. "
                    "Falling back to Triton/FLA.",
                    "; ".join(reasons),
                )
                return backend, "triton"
            return backend, "aiter_flydsl"
        if backend == "hip":
            if not is_hip_gdn_available():
                raise RuntimeError(
                    "GDN prefill backend 'hip' was requested but "
                    "_rocm_C.rdna35_gdn_chunked is unavailable. It is built "
                    "and registered only for RDNA3.5 (gfx1150-gfx1153)."
                )
            reasons = _hip_gdn_unsupported_reasons(vllm_config, head_k_dim, head_v_dim)
            if reasons:
                logger.warning_once(
                    "GDN prefill backend 'hip' was requested but %s. "
                    "Falling back to Triton/FLA.",
                    "; ".join(reasons),
                )
                return backend, "triton"
            return backend, "hip"
        if backend == "auto":
            from vllm.platforms.rocm import on_gfx1151, on_mi3xx

            if (
                on_mi3xx()
                and not _aiter_flydsl_unsupported_reasons(
                    vllm_config, head_k_dim, head_v_dim
                )
                and rocm_aiter_ops.is_gdn_flydsl_prefill_available()
            ):
                return backend, "aiter_flydsl"
            if (
                on_gfx1151()
                and not _hip_gdn_unsupported_reasons(
                    vllm_config, head_k_dim, head_v_dim
                )
                and is_hip_gdn_available()
            ):
                return backend, "hip"
        return backend, "triton"

    if backend in ("aiter_flydsl", "hip"):
        raise RuntimeError(
            f"GDN prefill backend '{backend}' was requested but it is a ROCm "
            f"backend and the current platform is {current_platform.device_name}."
        )

    if not current_platform.is_cuda():
        return backend, "triton"

    supports_flashinfer = False
    supports_cutedsl = False

    if current_platform.is_device_capability(90):
        supports_flashinfer = True
    elif (
        (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability_family(120)
        )
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        supports_flashinfer = _is_libs_cu13_install_intact()
        supports_cutedsl = current_platform.is_device_capability_family(100)
        if not supports_flashinfer:
            logger.warning_once(
                "FlashInfer Blackwell GDN requires an intact nvidia-cutlass-dsl"
                "-libs-cu13 install, but some on-disk files do not match the "
                "SHA-256 declared in its RECORD (install-order race in "
                "nvidia-cutlass-dsl packaging -- see "
                "https://github.com/NVIDIA/cutlass/issues/3170 and "
                "https://github.com/NVIDIA/cutlass/issues/3259). Falling back "
                "to Triton/FLA. Repair with: pip install --force-reinstall "
                "--no-deps nvidia-cutlass-dsl-libs-cu13"
            )
    elif (
        current_platform.is_device_capability_family(110)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        supports_cutedsl = True

    if backend in ["flashinfer", "auto"] and supports_flashinfer:
        return backend, "flashinfer"
    if backend == "cutedsl" and supports_cutedsl:
        return backend, "cutedsl"
    return backend, "triton"


def _log_gdn_backend_decision(
    vllm_config: VllmConfig,
    requested_backend: str,
    active_backend: str,
) -> None:
    """Log the GDN prefill backend choice in the attention-selector style."""
    head_k_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
    )

    if current_platform.is_cpu():
        logger.info_once(
            "Using %s GDN prefill kernel (head_k_dim=%s).",
            "CPU",
            head_k_dim,
        )
        return
    elif current_platform.is_xpu():
        return

    chosen = {
        "flashinfer": "FlashInfer",
        "cutedsl": "CuteDSL",
        "aiter_flydsl": "AITER FlyDSL",
        "hip": "HIP",
        "triton": "Triton/FLA",
        "sycl": "SYCL",
    }[active_backend]
    logger.info_once(
        "Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).",
        chosen,
        requested_backend,
        head_k_dim,
    )
    if active_backend == "flashinfer" and current_platform.is_device_capability(90):
        logger.warning_once(
            "FlashInfer GDN prefill is JIT-compiled; first run may take a "
            "while. Set --gdn-prefill-backend triton to skip JIT.",
        )


@functools.cache
def _flashinfer_supports_indexed_prefill_state() -> bool:
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    try:
        parameters = inspect.signature(chunk_gated_delta_rule).parameters
    except (TypeError, ValueError):
        return False
    return "state_indices" in parameters and "output_state" in parameters


def fi_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    use_cp: Literal["auto"] | bool = "auto",
    output: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    prepared_inputs: bool = False,
):
    from flashinfer.gdn_prefill import (
        chunk_gated_delta_rule as chunk_gated_delta_rule_fi,
    )

    if prepared_inputs and use_qk_l2norm_in_kernel:
        raise ValueError("Prepared GDN inputs must already be normalized")
    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q)
        k = l2norm_fwd(k)

    # use flashinfer implementation
    if not prepared_inputs:
        q = q.squeeze(0).contiguous()
        k = k.squeeze(0).contiguous()
        v = v.squeeze(0).contiguous()

        g = g.squeeze(0).contiguous()
        beta = beta.squeeze(0).contiguous()
    # Indexed SM120 prefill reads and writes the BF16 cache directly.
    fi_state = (
        initial_state if state_indices is not None else initial_state.to(torch.float32)
    )
    state_kwargs = (
        {"state_indices": state_indices, "output_state": initial_state}
        if state_indices is not None
        else {}
    )
    fi_g = g if prepared_inputs else g.to(torch.float32)
    fi_beta = beta if prepared_inputs else beta.to(torch.float32)
    # cu_seqlens goes through as is: FlashInfer accepts int32 and int64.
    result = chunk_gated_delta_rule_fi(
        q=q,
        k=k,
        v=v,
        g=fi_g,
        beta=fi_beta,
        initial_state=fi_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        output=output,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        use_cp=use_cp,
        **state_kwargs,
    )
    # FlashInfer returns (output, state) when output_final_state=True,
    # or just output when output_final_state=False.
    # Unsqueeze back to 4D (1, L, H, D) to match fla output format
    if output_final_state:
        result_output, final_state = result
        return result_output.unsqueeze(0), final_state
    else:
        return result.unsqueeze(0), None


def _warmup_flashinfer_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    checkpoint_buffer_spec: tuple[tuple[int, ...], torch.dtype] | None,
    use_indexed_prefill_state: bool,
) -> None:
    """Warm the FlashInfer GDN variants selected by serving metadata."""
    # g arrives in log space; FlashInfer takes exp(g).
    g = torch.exp(g.to(torch.float32))
    checkpoint_buffers: list[torch.Tensor | None] = [None]
    if checkpoint_buffer_spec is not None:
        # Include the maximum batch-owned checkpoint scratch in the profile.
        shape, dtype = checkpoint_buffer_spec
        checkpoint_buffers.append(torch.empty(shape, dtype=dtype, device=q.device)[:1])
    # The GDN attention metadata builder converts prefill offsets to int64.
    # CuTe-DSL includes this dtype in its compilation key.
    cu_seqlens = torch.tensor([0, q.shape[1]], device=q.device, dtype=torch.int64)
    checkpoint_cu_starts = torch.tensor([0, 1], device=q.device)
    state_indices_options: list[torch.Tensor | None] = [None]
    if (
        use_indexed_prefill_state
        and q.dtype == torch.bfloat16
        and tuple(q.shape[-2:]) == (16, 128)
        and state.dtype == torch.bfloat16
        and tuple(state.shape[1:]) == (16, 128, 128)
        and tuple(state.stride()[1:]) == (16384, 128, 1)
    ):
        state_indices_options.append(torch.zeros(1, dtype=torch.int32, device=q.device))
    for use_cp, state_checkpoints, state_indices in itertools.product(
        ("auto", False), checkpoint_buffers, state_indices_options
    ):
        has_checkpoint = state_checkpoints is not None
        fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=False,
            use_cp=use_cp,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts if has_checkpoint else None,
            checkpoint_every_n_tokens=q.shape[1] if has_checkpoint else 0,
            state_indices=state_indices,
        )


@CustomOp.register("chunk_gated_delta_rule")
class ChunkGatedDeltaRule(CustomOp):
    def __init__(self) -> None:
        super().__init__()
        vllm_config = get_current_vllm_config()
        backend, active_backend = _resolve_gdn_prefill_backend(vllm_config)
        self.gdn_prefill_backend = active_backend

        if backend in ("flashinfer", "cutedsl") and active_backend != backend:
            logger.warning_once(
                "GDN prefill backend '%s' is selected but cannot use this "
                "kernel on the current platform. Falling back to Triton/FLA.",
                backend,
            )
        _log_gdn_backend_decision(vllm_config, backend, active_backend)

        # On XPU "sycl" bypasses this module entirely (fused whole-layer op),
        # so the chunked prefill path stays on Triton/FLA.

        if active_backend == "flashinfer":
            self._forward_method = self.forward_cuda
        elif active_backend == "cutedsl":
            self._forward_method = self.forward_cutedsl
        elif active_backend == "aiter_flydsl":
            self._forward_method = self.forward_aiter_flydsl
        elif active_backend == "hip":
            self._forward_method = self.forward_hip
        else:
            self._forward_method = self.forward_native

    def forward_cuda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        # g is in log space in this dispatch layer (shared with the Triton/FLA
        # backends); FlashInfer takes exp(g), so exp here.
        g = torch.exp(g.to(torch.float32))
        o, final_state = fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output=core_attn_out,
        )
        return o, final_state

    def forward_native(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        return fla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            core_attn_out=core_attn_out,
        )

    def forward_cutedsl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
            chunk_gated_delta_rule_cutedsl,
        )

        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        assert cu_seqlens is not None
        assert chunk_indices is not None
        assert chunk_offsets is not None

        o, final_state = chunk_gated_delta_rule_cutedsl(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            core_attn_out=core_attn_out,
        )
        if not output_final_state:
            final_state = None
        return o, final_state

    def forward_aiter_flydsl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        o, final_state = rocm_aiter_ops.gdn_flydsl_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            aiter_prefill_metadata=aiter_prefill_metadata,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if core_attn_out is not None:
            o_flat = o.reshape(-1)
            core_attn_out.reshape(-1)[: o_flat.numel()].copy_(o_flat)
        return o, final_state

    def forward_hip(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        if not is_hip_gdn_supported(q, v, cu_seqlens):
            return self.forward_native(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                core_attn_out=core_attn_out,
            )

        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        assert cu_seqlens is not None
        o, final_state = chunk_gdn_hip_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=k.shape[-1] ** -0.5,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            core_attn_out=core_attn_out,
        )
        if not output_final_state:
            final_state = None
        return o, final_state


@PluggableLayer.register("qwen_gated_delta_net_attention")
class QwenGatedDeltaNetAttention(GatedDeltaNetAttention):
    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        if not envs.VLLM_GDN_MTP_RESET_POOL_CACHE:
            return

        # All Qwen3.5 GDN layers use the same state-pool layout. Reset once
        # when the allocator changes from the profiling pool to the final
        # pool; repeated layer bindings then keep the already-correct cache.
        state = self.kv_cache[1]
        signature = (tuple(state.shape), tuple(state.stride()))
        global _FLASHINFER_GDN_MTP_POOL_SIGNATURE
        if signature == _FLASHINFER_GDN_MTP_POOL_SIGNATURE:
            return
        if _reset_flashinfer_gdn_mtp_pool_cache():
            logger.info_once(
                "Reset FlashInfer GDN MTP CuTe cache for state pool shape=%s "
                "stride=%s.",
                tuple(state.shape),
                tuple(state.stride()),
            )
        _FLASHINFER_GDN_MTP_POOL_SIGNATURE = signature

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
        )

    def __init__(
        self,
        config: Qwen3NextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        gqa_interleaved_layout=False,
        reduce_results: bool = True,
        overlap_ba_proj: bool = False,
        fused_gdn_gated_rms_norm: (
            Callable[..., torch.Tensor | QuantizedActivation] | None
        ) = None,
    ) -> None:
        super().__init__(config, vllm_config, prefix)

        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.gqa_interleaved_layout = gqa_interleaved_layout
        self.gdn_xpu_backend: str | None = None
        self.qkvz_layout = "interleaved" if gqa_interleaved_layout else "flat"
        # Cache the device-family query during construction.  The forward
        # methods are inside the torch.compile region, where platform
        # capability helpers are not Dynamo-compatible Python functions.
        self._is_sm120 = bool(
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
        if current_platform.is_xpu():
            requested, gdn_xpu_backend = _resolve_gdn_prefill_backend(vllm_config)
            _log_gdn_backend_decision(vllm_config, requested, gdn_xpu_backend)
            self.gdn_xpu_backend = gdn_xpu_backend
            self._forward_method = self.forward_xpu
        elif current_platform.is_cpu():
            from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
                register_cpu_gdn_attention_ops,
            )

            register_cpu_gdn_attention_ops()
            self._forward_method = self.forward_cpu
        elif current_platform.is_rocm():
            self._forward_method = self.forward_hip
        else:
            self._forward_method = self.forward_cuda

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_kernel_size,
            output_size=self.conv_dim,
            bias=False,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)

        # projection of the input hidden states
        # Qwen3-Next and Qwen3.5 has a different qkv_proj layout,
        # we need to create qkvz_proj adaptively here.
        # When create_in_proj_qkvz is False (e.g. LoRA enabled in Qwen3.5),
        # in_proj_qkv and in_proj_z are created separately instead.
        self.in_proj_qkvz = self.create_qkvz_proj(
            hidden_size=self.hidden_size,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvz",
        )

        # ba_proj doesn't support blockwise fp8 quantization.
        # Qwen3-Next and Qwen3.5 have different in_proj_ba checkpoint
        # layouts, so we use a factory method to create the projection.
        self.in_proj_ba = self.create_ba_proj(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_ba",
        )
        self.disable_tp_for_ba_proj = self.maybe_disable_tp(self.quant_config)
        # Opt-in, for callers outside torch.compile (compiled callers would need a
        # custom op or Dynamo stream tracing; not validated). Plain cuBLAS ba GEMM only:
        # FlashInfer GEMMs share a process-wide workspace. Off with ubatching and LoRA.
        self._ba_stream = None
        ba_method = self.in_proj_ba.quant_method
        if (
            overlap_ba_proj
            and current_platform.is_cuda()
            and isinstance(ba_method, UnquantizedLinearMethod)
            and ba_method._gemm_impl is cuda_unquantized_gemm
            and not vllm_config.parallel_config.use_ubatching
            and vllm_config.lora_config is None
        ):
            self._ba_stream = aux_stream()
            self._ba_events = (torch.cuda.Event(), torch.cuda.Event())

        query_key_settings = (self.key_dim, 0, False)
        value_settings = (self.value_dim, 0, False)

        self.conv1d.weight.weight_loader = mamba_v2_sharded_weight_loader(
            [
                query_key_settings,
                query_key_settings,
                value_settings,
            ],
            self.tp_size,
            self.tp_rank,
        )

        # selective projection used to make dt, B and C input dependent

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(
            torch.ones(self.num_v_heads // self.tp_size),
        )
        self.A_log = nn.Parameter(
            torch.empty(
                divide(self.num_v_heads, self.tp_size),
                dtype=torch.float32,
            )
        )

        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        output_gate_type = getattr(config, "output_gate_type", "silu")
        if output_gate_type == "swish":
            output_gate_type = "silu"
        assert output_gate_type in ["silu", "swish", "sigmoid"], (
            f"unsupported {output_gate_type=}"
        )

        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            group_size=None,
            norm_before_gate=True,
            activation=output_gate_type,
            device=current_platform.current_device(),
        )

        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=self.quant_config,
            prefix=f"{prefix}.out_proj",
        )

        self.chunk_gated_delta_rule = ChunkGatedDeltaRule()
        self.gdn_prefill_backend = self.chunk_gated_delta_rule.gdn_prefill_backend
        self._use_indexed_prefill_state = (
            self._is_sm120
            and self.gdn_prefill_backend == "flashinfer"
            and _flashinfer_supports_indexed_prefill_state()
        )
        self._prefill_kernels_warmed_up = False
        self.vllm_config = vllm_config
        # FlashInfer's prefill emits mid-prefill states, so an align-mode
        # checkpoint needs no split prefill.
        self._checkpoint_alignment: int | None = None
        if (
            vllm_config.cache_config.mamba_cache_mode == "align"
            and self.gdn_prefill_backend == "flashinfer"
        ):
            self._checkpoint_alignment = FLASHINFER_GDN_CHECKPOINT_ALIGNMENT
            self._max_num_batched_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )
        self.enable_packed_recurrent_decode = (
            envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE
        )
        # Off by default; the Qwen3.5 NVIDIA variant passes a fused gated RMS
        # norm that reads z strided from the packed qkvz projection and
        # returns the out_proj input: `out`, or a pre-quantized activation.
        self._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm
        # FlashInfer's fused decode API requires the b/a projection in a
        # transposed dense layout and a zero vector when conv1d has no bias.
        # These are built lazily after model weights and KV-cache tensors exist.
        self._flashinfer_gdn_w_ba: torch.Tensor | None = None
        self._flashinfer_gdn_w_ba_key: tuple | None = None
        self._flashinfer_gdn_conv_bias: torch.Tensor | None = None
        self._flashinfer_gdn_conv_bias_key: tuple | None = None
        self.gdn_decode_kernel = envs.VLLM_GDN_DECODE_KERNEL.strip().lower()
        if self.gdn_decode_kernel == "cuda" and current_platform.is_cuda_alike():
            reason = self._fused_gdn_decode_unsupported_reason(vllm_config)
            if reason is not None:
                if "VLLM_GDN_DECODE_KERNEL" in os.environ:
                    raise ValueError(
                        f"VLLM_GDN_DECODE_KERNEL=cuda is not supported: {reason}"
                    )
                if self.speculative_config is not None:
                    logger.info_once(
                        "Falling back to the Triton GDN spec decode path: %s",
                        reason,
                    )
                self.gdn_decode_kernel = "triton"
        elif current_platform.is_cpu():
            self.gdn_decode_kernel = "CPU"
        elif current_platform.is_xpu():
            self.gdn_decode_kernel = "XPU"

        self.enable_fused_gdn_spec_decode = (
            self.gdn_decode_kernel == "cuda" and self.speculative_config is not None
        )
        if self.speculative_config is not None:
            logger.info_once("GDN spec decode kernel: %s", self.gdn_decode_kernel)
        self.enable_fused_gdn_decode = self.gdn_decode_kernel == "cuda"
        if self._is_sm120 and self.enable_fused_gdn_decode:
            logger.info_once(
                "Using the legacy SM120 GDN FlashInfer/FLA path; disabling "
                "the generic fused post-conv decode wrapper."
            )
        logger.info_once("GDN decode kernel: %s", self.gdn_decode_kernel)

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def get_prefill_checkpoint_alignment(self) -> int | None:
        return self._checkpoint_alignment

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        spec = super().get_kv_cache_spec(vllm_config)
        if not self._exports_checkpoints or not isinstance(spec, MambaSpec):
            return spec
        # FlashInfer emits states at one stride for the whole batch, the gcd of
        # the offsets; keeping every offset on the prefix-cache grid keeps that
        # stride a multiple of the grid, which bounds the states emitted.
        return replace(
            spec,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=get_mamba_prefill_checkpoint_grid(vllm_config),
        )

    @functools.cached_property
    def _exports_checkpoints(self) -> bool:
        # Known only once every layer is built: a Mamba layer that cannot
        # checkpoint (e.g. Qwen4Exp's PLE short conv) keeps the scheduler
        # splitting the prefill instead.
        return (
            self._checkpoint_alignment is not None
            and get_mamba_prefill_checkpoint_alignment(self.vllm_config) is not None
        )

    @functools.cached_property
    def _checkpoint_buffer_spec(self) -> tuple[tuple[int, ...], torch.dtype]:
        # Offsets on the grid emit at most one state per grid step of a batch.
        # Read lazily: the block size is final only after the model is built.
        return (
            (
                cdiv(
                    self._max_num_batched_tokens,
                    get_mamba_prefill_checkpoint_grid(self.vllm_config),
                ),
                self.num_v_heads // self.tp_size,
                self.head_v_dim,
                self.head_k_dim,
            ),
            torch.float32,
        )

    def _fused_gdn_decode_unsupported_reason(
        self, vllm_config: VllmConfig
    ) -> str | None:
        conv_state_dtype, recurrent_state_dtype = self.get_state_dtype()
        narrow_fp16_state = (
            envs.VLLM_QWEN3_5_FP16_SSM
            and recurrent_state_dtype == torch.float16
            and self._is_sm120
            and self.tp_size == 2
            and (self.hidden_size, self.num_v_heads) in ((5120, 48), (2048, 32))
            and self.num_k_heads == 16
            and vllm_config.speculative_config is None
            and vllm_config.lora_config is None
            and self.enable_packed_recurrent_decode
            and self.norm.activation == "silu"
        )
        if (
            self.gqa_interleaved_layout
            or self.head_k_dim != 128
            or self.head_v_dim != 128
            or self.norm.activation not in ("silu", "sigmoid")
            or vllm_config.model_config.dtype != torch.bfloat16
            or conv_state_dtype != torch.bfloat16
            or (
                recurrent_state_dtype not in FUSED_GDN_STATE_DTYPES
                and not narrow_fp16_state
            )
            or not current_platform.has_device_capability(80)
        ):
            return (
                "the fused CUDA kernel requires a BF16 GDN model with "
                "K=V=128, SiLU or sigmoid gating, non-interleaved GQA "
                "layout, BF16 convolution cache, BF16 or FP32 recurrent "
                "state, and a GPU with compute capability 8.0+"
            )
        if not supports_fused_mtp_decode():
            return "torch.ops._C.fused_gdn_decode_post_conv_mtp is not built"
        return None

    def create_qkvz_proj(
        self,
        hidden_size: int,
        key_dim: int,
        value_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        # When gqa_interleaved_layout=True (Qwen3-Next), qkvz weights are
        # stored as a single fused tensor with interleaved GQA layout, so we
        # use one output shard to preserve the interleaving across TP ranks.
        # When gqa_interleaved_layout=False (Qwen3.5), the checkpoint has
        # separate q, k, v, z weights, so we use 4 independent output sizes.
        output_sizes = (
            [sum((key_dim, key_dim, value_dim, value_dim))]
            if self.gqa_interleaved_layout
            else [key_dim, key_dim, value_dim, value_dim]
        )
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_ba_proj(
        self,
        hidden_size: int,
        num_v_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        # When gqa_interleaved_layout=True (Qwen3-Next), in_proj_ba is stored
        # as a single fused weight [b_g0, a_g0, b_g1, a_g1, ...] interleaved
        # by key-head group; a single output shard preserves this across TP.
        # When gqa_interleaved_layout=False (Qwen3.5), in_proj_b and in_proj_a
        # are separate checkpoint weights, so we use 2 independent output sizes.
        output_sizes = (
            [num_v_heads * 2] if self.gqa_interleaved_layout else [num_v_heads] * 2
        )
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
            disable_tp=self.maybe_disable_tp(quant_config),
        )

    def maybe_disable_tp(self, quant_config: QuantizationConfig | None) -> bool:
        """Whether to replicate ba_proj instead of TP-sharding it.

        Marlin requires output_size_per_partition >= MIN_THREAD_N=64, which
        the Qwen3.5 non-interleaved [num_v_heads]*2 layout violates at TP>=2
        (e.g. num_v_heads=64, TP=4 -> 16). Replicating the projection keeps
        each rank above the Marlin threshold; forward() then slices b/a to
        the local TP partition. Qwen3-Next's interleaved [num_v_heads*2]
        layout is unaffected and stays TP-sharded.

        See https://github.com/vllm-project/vllm/issues/35924
        """
        return (
            current_platform.is_cuda()
            and not self.gqa_interleaved_layout
            and isinstance(quant_config, (AutoAWQConfig, AutoGPTQConfig, INCConfig))
        )

    def split_ba(self, ba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, a = ba.chunk(2, dim=-1)
        if self.disable_tp_for_ba_proj and self.tp_size > 1:
            # ba_proj is replicated for Marlin; slice b/a to local TP rank.
            ba_chunk = self.num_v_heads // self.tp_size
            ba_start = self.tp_rank * ba_chunk
            b = b[:, ba_start : ba_start + ba_chunk]
            a = a[:, ba_start : ba_start + ba_chunk]
        return b, a

    def fix_query_key_value_ordering(
        self,
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
    ):
        """Derives `query`, `key` and `value` tensors from `mixed_qkvzba`."""
        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = mixed_ba.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]

        # [b, sq, ng, (hn + hn + np/ng * hn + np/ng + np/ng)]
        # --> [b, sq, ng, hn], [b, sq, ng, hn], [b, sq, ng, np/ng * hn],
        #  [b, sq, ng, np/ng * hn], [b, sq, ng, np/ng], [b, sq, ng, np/ng]
        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=2)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=2)

        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), -1, self.head_v_dim)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b = b.reshape(b.size(0), self.num_v_heads // self.tp_size)
        a = a.reshape(a.size(0), self.num_v_heads // self.tp_size)

        return query, key, value, z, b, a

    @torch.compile(fullgraph=True)
    def prepare_gdn_attention_core_inputs(
        self,
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
        num_tokens: int,
    ):
        """Derives mixed_qkv, z, b, a from projected qkvz/ba for the GDN custom op.

        For gqa_interleaved_layout (Qwen3-Next): unpack the interleaved
        [ng, (hk + hk + np/ng*hv + np/ng*hv)] layout into contiguous qkv.
        For non-interleaved layout (Qwen3.5): simple split along last dim.
        """
        if not self.gqa_interleaved_layout:
            # Qwen3.5: weights are in [q, k, v, z] order
            assert num_tokens == mixed_qkvz.shape[0]
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z_flat = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            n = mixed_qkvz.shape[0]
            z_out = z_flat.reshape(n, -1, self.head_v_dim)
            b, a = mixed_ba.chunk(2, dim=-1)
            return mixed_qkv, z_out, b, a

        # Qwen3-Next: interleaved GQA layout
        base_shape_qkvz = mixed_qkvz.size()[:-1]
        base_shape_ba = mixed_ba.size()[:-1]
        ng = self.num_k_heads // self.tp_size

        new_tensor_shape_qkvz = base_shape_qkvz + (
            ng,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = base_shape_ba + (
            ng,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]

        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=-1)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=-1)

        mixed_qkv_logical = torch.cat(
            [
                query.reshape(num_tokens, -1),
                key.reshape(num_tokens, -1),
                value.reshape(num_tokens, -1),
            ],
            dim=-1,
        )

        # The split above produces non-contiguous views into the interleaved
        # buffer.  Concatenating everything into a single flat tensor forces a
        # contiguous copy, then slicing back out gives contiguous q/k/v/z/b/a
        # tensors that downstream kernels require.  Doing this in one cat+slice
        # keeps torch.compile in a single Triton graph instead of emitting
        # separate copy kernels per tensor.  The original code used
        # rearrange(...).contiguous() on each tensor individually.
        fused = torch.cat(
            [
                mixed_qkv_logical.reshape(-1),
                z.reshape(-1),
                b.reshape(-1),
                a.reshape(-1),
            ],
            dim=0,
        )

        curr = 0
        qkv_numel = mixed_qkv_logical.numel()
        z_numel = z.numel()
        b_numel = b.numel()
        a_numel = a.numel()

        mixed_qkv_out = fused[curr : curr + qkv_numel].view(num_tokens, -1)
        curr += qkv_numel

        z_out = fused[curr : curr + z_numel].view(
            num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim
        )
        curr += z_numel

        b_out = fused[curr : curr + b_numel].view(
            num_tokens, self.num_v_heads // self.tp_size
        )
        curr += b_numel

        a_out = fused[curr : curr + a_numel].view(
            num_tokens, self.num_v_heads // self.tp_size
        )

        return mixed_qkv_out, z_out, b_out, a_out

    def rearrange_mixed_qkv(self, mixed_qkv):
        """Split packed qkv into contiguous (1, seq, heads, dim) tensors.

        The original code used ``rearrange(x, "l (h d) -> 1 l h d", d=...)``
        followed by ``.contiguous()`` on each tensor.  This version flattens
        all three splits into a single buffer via ``torch.cat`` so that
        torch.compile emits one Triton copy kernel instead of three separate
        contiguous() calls.
        """
        if mixed_qkv is None:
            return None, None, None

        seq_len = mixed_qkv.shape[0]
        q_dim = self.key_dim // self.tp_size
        k_dim = self.key_dim // self.tp_size
        v_dim = self.value_dim // self.tp_size

        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)

        fused = torch.cat(
            [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0
        )

        q_size = seq_len * q_dim
        k_size = seq_len * k_dim

        q_contig = fused[0:q_size]
        k_contig = fused[q_size : q_size + k_size]
        v_contig = fused[q_size + k_size :]

        query = q_contig.view(1, seq_len, -1, self.head_k_dim)
        key = k_contig.view(1, seq_len, -1, self.head_k_dim)
        value = v_contig.view(1, seq_len, -1, self.head_v_dim)

        return query, key, value

    def rearrange_mixed_qkv_flashinfer(self, mixed_qkv):
        """Expose packed qkv as non-contiguous views for FlashInfer MTP.

        FlashInfer's dynamic-layout MTP entry point accepts split views into
        the row-packed convolution output.  Keeping the original row stride
        avoids the intermediate ``torch.cat`` used by
        :meth:`rearrange_mixed_qkv`; the generic FLA and attention paths still
        use the contiguous layout above because their kernels have different
        layout contracts.
        """
        if mixed_qkv is None:
            return None, None, None

        q_dim = self.key_dim // self.tp_size
        k_dim = self.key_dim // self.tp_size
        v_dim = self.value_dim // self.tp_size
        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)

        # The leading dimension remains the packed QKV width.  ``view`` is
        # valid because each split has a contiguous innermost head dimension;
        # FlashInfer marks these layouts dynamic and consumes the stride
        # directly.
        seq_len = mixed_qkv.shape[0]
        query = query.view(1, seq_len, -1, self.head_k_dim)
        key = key.view(1, seq_len, -1, self.head_k_dim)
        value = value.view(1, seq_len, -1, self.head_v_dim)
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_method(hidden_states)

    def _output_projection(
        self,
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Part 3: RMSNormGated + output linear projection.

        The RMSNormGated + quant sequence is eligible for fusion
        by the compilation pass when fuse_norm_quant is enabled.
        """
        core_attn_out = self.norm(core_attn_out, z)
        output, _ = self.out_proj(core_attn_out.flatten(-2))
        return output

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """ROCm forward using AITER Triton fused projection+attention when
        available, otherwise falling back to the generic CUDA path."""
        if GDN_AITER_TRITON_AVAILABLE and not self.enable_fused_gdn_spec_decode:
            num_tokens = hidden_states.size(0)
            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            projected_states_ba, _ = self.in_proj_ba(hidden_states)
            projected_states_qkvz = projected_states_qkvz.view(num_tokens, -1)
            projected_states_ba = projected_states_ba.view(num_tokens, -1)
            core_attn_out = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            z = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=projected_states_qkvz.dtype,
                device=projected_states_qkvz.device,
            )

            torch.ops.vllm.qwen_gdn_attention_core(
                projected_states_qkvz,
                projected_states_ba,
                z,
                core_attn_out,
                hidden_states,
                layer_name=_encode_layer_name(self.prefix),
                use_aiter=True,
            )

            return self._output_projection(core_attn_out, z)
        else:
            return self.forward_cuda(hidden_states)

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        qkvz_input: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        """Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection

        ``qkvz_input``, if given, is ``hidden_states`` pre-quantized for
        in_proj_qkvz; in_proj_ba still reads ``hidden_states``.
        """
        num_tokens = hidden_states.size(0)
        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        if getattr(self, "_mach_projection_parallel", False):
            mixed_qkvz, ba = torch.ops.vllm.mach_mxfp8_parallel_projection(
                hidden_states, self.prefix
            )
        else:
            qkvz_in = hidden_states if qkvz_input is None else qkvz_input
            if self._ba_stream is None:
                mixed_qkvz, _ = self.in_proj_qkvz(qkvz_in)
                ba, _ = self.in_proj_ba(hidden_states)
            else:
                # Hide the tiny ba GEMM on the aux stream. Only under CUDA graph
                # capture: eagerly the stream switch costs more host time than it
                # saves. ba is enqueued first (aux-first order); qkvz-first
                # regressed block-FP8 qkvz from ~100 tokens.
                start, done = self._ba_events
                mixed_qkvz, (ba,) = execute_in_parallel(
                    lambda: self.in_proj_qkvz(qkvz_in)[0],
                    [lambda: self.in_proj_ba(hidden_states)[0]],
                    start,
                    [done],
                    [self._ba_stream],
                    enable=num_tokens <= _BA_PROJ_OVERLAP_MAX_TOKENS
                    and torch.cuda.is_current_stream_capturing(),
                )

        use_fused_gdn_spec_decode = (
            self.enable_fused_gdn_spec_decode
            and not self._is_sm120
            and hidden_states.dtype == torch.bfloat16
            and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
        )
        if use_fused_gdn_spec_decode:
            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                mixed_qkvz,
                ba,
                core_attn_out,
                hidden_states,
                layer_name=_encode_layer_name(self.prefix),
            )
            output, _ = self.out_proj(core_attn_out.flatten(-2))
            return output

        if self.gqa_interleaved_layout:
            # Qwen3-Next: unpack the interleaved GQA layout
            query, key, value, z, b, a = self.fix_query_key_value_ordering(
                mixed_qkvz, ba
            )
            query, key, value = map(
                lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
            )
            mixed_qkv = torch.cat((query, key, value), dim=-1)
        else:
            # Qwen3.5: weights are already in [q, k, v, z] and [b, a] order
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            if self._fused_gdn_gated_rms_norm is None:
                z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = self.split_ba(ba)

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        # Uninitialized like the other attention backends: _forward_core
        # writes every row up to num_actual_tokens. Padding rows behind it
        # are only read by row-wise ops and never reach sampled outputs.
        core_attn_out = torch.empty(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        # b/a may stay strided chunk views of ba: the packed decode, prefill
        # (fused_post_conv_prep) and ROCm fallback kernels consume row strides
        # directly, and fused_sigmoid_gating_delta_rule_update contiguous()
        # internally where needed.
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            hidden_states,
            layer_name=_encode_layer_name(self.prefix),
        )

        if (
            self._fused_gdn_gated_rms_norm is not None
            and not self.gqa_interleaved_layout
        ):
            out2d = core_attn_out.view(num_tokens, -1)
            out_proj_input = self._fused_gdn_gated_rms_norm(
                x=out2d,
                z=z,
                weight=self.norm.weight,
                out=out2d,
                out_proj=self.out_proj,
                eps=self.norm.eps,
                num_v_heads=self.num_v_heads // self.tp_size,
                head_v_dim=self.head_v_dim,
                norm_before_gate=self.norm.norm_before_gate,
                activation=self.norm.activation,
            )
            output, _ = self.out_proj(out_proj_input)
            return output

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        return self._output_projection(core_attn_out, z)

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op, SYCL or Triton per --gdn-prefill-backend)
        3. Output projection
        """
        num_tokens = hidden_states.size(0)

        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)

        # ============================================================
        # Part 2: Core Attention
        # ============================================================
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        if self.gdn_xpu_backend == "triton":
            # Triton consumes unpacked q/k/v/z/b/a; the SYCL op unpacks
            # internally and takes the raw projections instead.
            mixed_qkv, z, b, a = self.prepare_gdn_attention_core_inputs(
                projected_states_qkvz, projected_states_ba, num_tokens
            )
            torch.ops.vllm.qwen_gdn_attention_core(
                mixed_qkv,
                b.contiguous(),
                a.contiguous(),
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )
        else:
            z = torch.empty_like(core_attn_out)
            torch.ops.vllm.gdn_attention_core_xpu(
                core_attn_out,
                z,
                projected_states_qkvz,
                projected_states_ba,
                self.prefix,
            )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        return self._output_projection(core_attn_out, z)

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        assert not hasattr(self, "in_proj_qkv"), "lora isn't supported on CPU."

        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)

        if self.gqa_interleaved_layout:
            # Qwen3-Next: unpack the interleaved GQA layout
            query, key, value, z, b, a = self.fix_query_key_value_ordering(
                mixed_qkvz, ba
            )
            query, key, value = map(
                lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
            )
            mixed_qkv = torch.cat((query, key, value), dim=-1)
        else:
            # Qwen3.5: weights are already in [q, k, v, z] and [b, a] order
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = ba.chunk(2, dim=-1)

        num_tokens = hidden_states.size(0)
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        torch.ops.vllm.cpu_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            _encode_layer_name(self.prefix),
        )

        return self._output_projection(core_attn_out, z)

    def _warmup_prefill_kernels(self, qkv_or_qkvz: torch.Tensor, v_dim: int) -> None:
        """Warm up GDN prefill kernels during V1 profiling.

        During V1 profile runs, ``_forward_core`` returns early because
        ``attn_metadata`` is ``None``, so the autotuned kernels used by
        ``chunk_gated_delta_rule`` (e.g. ``solve_tril``,
        ``chunk_scaled_dot_kkt``) are never invoked.  After profiling,
        vLLM allocates KV cache using most of the remaining GPU memory.
        When the first real inference triggers the autotuner it OOMs
        because there is not enough memory left for benchmarking.

        This method runs minimal forward passes through
        ``chunk_gated_delta_rule`` with small dummy tensors to force
        autotuning while GPU memory is still plentiful.  The autotuner
        results are cached globally, so only the first layer incurs
        actual benchmarking cost.

        All kernels including ``chunk_fwd_kernel_o`` now use a fixed
        ``BT = chunk_size`` (64).  A single warmup pass with T = 64
        is sufficient to populate the autotuner cache.

        The decode path uses ``gdn_aiter_fused_rearrange_sigmoid_gated_delta_rule``
        which has fixed kernel parameters (no autotuning), so only the
        prefill (chunked) path needs warming up.
        """
        if self._prefill_kernels_warmed_up:
            return
        self._prefill_kernels_warmed_up = True

        device = qkv_or_qkvz.device
        dtype = qkv_or_qkvz.dtype
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        _, state_dtype = self.get_state_dtype()

        # All kernels use BT = chunk_size, so a single pass with T = chunk_size
        # is sufficient to populate every autotuner cache. Mirror the real
        # prefill path here: build q/k/v/g/beta via fused_post_conv_prep and
        # then run chunk_gated_delta_rule with in-kernel L2 norm disabled.
        T = FLA_CHUNK_SIZE
        dummy_mixed_qkv = torch.randn(
            T, qkv_or_qkvz.shape[-1] - v_dim, device=device, dtype=dtype
        )
        dummy_a = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        dummy_b = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=dummy_mixed_qkv,
            a=dummy_a,
            b=dummy_b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=num_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
        state = torch.zeros(
            1,
            num_v_heads,
            self.head_v_dim,
            self.head_k_dim,
            device=device,
            dtype=state_dtype,
        )
        cu_seqlens = torch.tensor([0, T], device=device, dtype=torch.int32)

        # CuteDSL kernels require metadata
        chunk_indices = None
        chunk_offsets = None
        aiter_prefill_metadata = None
        if self.gdn_prefill_backend == "cutedsl":
            from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
                prepare_metadata_cutedsl,
            )

            chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, T)
        elif self.gdn_prefill_backend == "aiter_flydsl":
            aiter_prefill_metadata = rocm_aiter_ops.build_gdn_flydsl_prefill_metadata(
                [T],
                cu_seqlens=cu_seqlens,
            )

        try:
            self.chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                use_qk_l2norm_in_kernel=False,
                aiter_prefill_metadata=aiter_prefill_metadata,
            )
            if self.gdn_prefill_backend == "flashinfer":
                self._warmup_flashinfer_prefill_variants(q, k, v, g, beta, state)
        except Exception:
            logger.warning(
                "GDN prefill kernel warmup (T=%d) failed for "
                "layer %s. First inference may OOM due to "
                "autotuner.",
                T,
                self.prefix,
                exc_info=True,
            )
        else:
            logger.debug(
                "GDN prefill kernel warmup (T=%d) completed for layer %s",
                T,
                self.prefix,
            )
        finally:
            del (
                dummy_mixed_qkv,
                q,
                k,
                v,
                dummy_a,
                dummy_b,
                g,
                beta,
                state,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
                aiter_prefill_metadata,
            )

        torch.accelerator.empty_cache()

    def _warmup_flashinfer_prefill_variants(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> None:
        """Compile every FlashInfer GDN prefill kernel a batch can dispatch to.

        FlashInfer builds separate kernels for its context-parallel route (few
        sequences) and its regular route, each with and without checkpoint
        output. A single sequence under ``use_cp="auto"`` takes the CP route
        wherever the heuristic can pick it; ``use_cp=False`` forces the other.
        """
        _warmup_flashinfer_gdn_prefill(
            q,
            k,
            v,
            g,
            beta,
            state,
            checkpoint_buffer_spec=(
                self._checkpoint_buffer_spec if self._exports_checkpoints else None
            ),
            use_indexed_prefill_state=self._use_indexed_prefill_state,
        )

    def _forward_core_rocm(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        z_out: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        """ROCm AITER fast path: conv1d + recurrent attention from packed
        qkvz/ba layout.

        For decode-only (no spec, no prefill) batches, dispatches directly to
        ``_forward_core_decode_aiter``. Otherwise unpacks the packed layout and
        falls through to ``_forward_core``.

        Args:
            qkvz: packed [q, k, v, z] projection (num_tokens, qkvz_dim)
            ba:   packed [b, a] gating vectors    (num_tokens, 2*num_heads)
            z_out: **output** buffer for z        (num_tokens, num_heads,
                   head_dim); mutated in-place.
            core_attn_out: Pre-allocated output buffer for attention results.

        """
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            v_dim = core_attn_out.shape[-1] * core_attn_out.shape[-2]
            self._warmup_prefill_kernels(qkvz, v_dim)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)

        if (
            attn_metadata.spec_sequence_masks is None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes > 0
            and not is_conv_state_dim_first()
        ):
            return self._forward_core_decode_aiter(
                qkvz=qkvz,
                ba=ba,
                z_out=z_out,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )

        core_attn_out.zero_()
        num_tokens_all = qkvz.shape[0]
        mixed_qkv, z, b, a = self.prepare_gdn_attention_core_inputs(
            qkvz, ba, num_tokens_all
        )
        z_out[:] = z
        self._forward_core(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
        )

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
    ):
        """Core conv1d + recurrent attention (standard path).

        Args:
            mixed_qkv: packed [q, k, v] projection (num_tokens, qkv_dim)
            b: beta gating vector                   (num_tokens, num_heads)
            a: alpha gating vector                  (num_tokens, num_heads)
            core_attn_out: Pre-allocated output buffer for attention results.
            hidden_states: Optional input for the fused projection path.

        """
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)

        if (
            self.enable_packed_recurrent_decode
            and attn_metadata.spec_sequence_masks is None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes > 0
        ):
            if hidden_states is not None and self._try_flashinfer_gdn_decode(
                hidden_states=hidden_states,
                mixed_qkv=mixed_qkv,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            ):
                return
            return self._forward_core_decode_non_spec(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )

        if (
            attn_metadata.spec_sequence_masks is not None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
            and attn_metadata.num_spec_decodes > 0
            and self._try_flashinfer_gdn_mtp_decode(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )
        ):
            return

        has_initial_state = attn_metadata.has_initial_state
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                a_spec = a
                b_spec = b
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                a_spec = a.index_select(0, spec_token_indx)
                b_spec = b.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        # 1.1: Process the multi-query part
        if spec_sequence_masks is not None:
            # spec_state_indices_tensor is always set when spec_sequence_masks is set
            assert spec_state_indices_tensor is not None
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[:, 0][  # type: ignore[index]
                    : attn_metadata.num_spec_decodes  # type: ignore[attr-defined]
                ],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_state_indices_tensor.size(-1),
                validate_data=False,
            )

        # 1.2: Process the remaining part
        conv_input_non_spec = mixed_qkv_non_spec
        # Split mixed non-spec-decode+prefill to process independently
        split_non_spec = (
            spec_sequence_masks is None
            and attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes > 0
        )
        num_decode_tokens = attn_metadata.num_decode_tokens

        nums_dict = attn_metadata.nums_dict
        conv_meta = nums_dict.get(8) if nums_dict is not None else None
        use_fused_conv_post = (
            attn_metadata.num_prefills > 0
            and mixed_qkv_non_spec is not None
            and conv_weights.size(1) == 4
            and conv_weights.stride(1) == 1
            and self.activation in (True, "silu", "swish", None)
            and conv_meta is not None
            and conv_meta.get("batch_ptr") is not None
            and conv_meta.get("token_chunk_offset_ptr") is not None
            and non_spec_query_start_loc is not None
            and non_spec_state_indices_tensor is not None
            and has_initial_state is not None
            and (not split_non_spec or num_decode_tokens == attn_metadata.num_decodes)
        )

        if use_fused_conv_post:
            assert mixed_qkv_non_spec is not None
            if split_non_spec:
                decode_in = mixed_qkv_non_spec[:num_decode_tokens]
                mixed_qkv_non_spec = causal_conv1d_update(
                    decode_in,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    self.activation,
                    conv_state_indices=non_spec_state_indices_tensor[  # type: ignore[index]
                        : attn_metadata.num_decodes
                    ],
                    validate_data=True,
                    out=torch.empty_like(decode_in),
                )
        elif attn_metadata.num_prefills > 0:
            assert mixed_qkv_non_spec is not None
            mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
            # - "cache_indices" updates the conv_state cache in positions
            #   pointed to by "state_indices_tensor"
            mixed_qkv_non_spec = causal_conv1d_fn(
                mixed_qkv_non_spec_T,
                conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=non_spec_state_indices_tensor,
                query_start_loc=non_spec_query_start_loc,
                metadata=attn_metadata,
            ).transpose(0, 1)
        elif attn_metadata.num_decodes > 0:
            assert mixed_qkv_non_spec is not None
            mixed_qkv_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=non_spec_state_indices_tensor[  # type: ignore[index]
                    : attn_metadata.num_actual_tokens  # type: ignore[attr-defined]
                ],
                validate_data=True,
            )
        else:
            mixed_qkv_non_spec = None

        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)

        if attn_metadata.num_prefills > 0:
            assert conv_input_non_spec is not None
            assert mixed_qkv_non_spec is not None, (
                "mixed_qkv_non_spec must be provided for prefill path"
            )
            if spec_sequence_masks is not None:
                a_non_spec = a.index_select(0, non_spec_token_indx)
                b_non_spec = b.index_select(0, non_spec_token_indx)
            else:
                a_non_spec = a
                b_non_spec = b

            prefill_len = (
                conv_input_non_spec.shape[0] - num_decode_tokens
                if split_non_spec
                else conv_input_non_spec.shape[0]
            )
            prefill_scratch = (
                attn_metadata.prefill_scratch
                if self.gdn_prefill_backend == "flashinfer"
                else None
            )
            scratch_key: tuple[object, ...] = ()
            scratch_buffers = None
            if prefill_scratch is not None:
                scratch_key = (
                    prefill_len,
                    self.num_k_heads // self.tp_size,
                    self.A_log.shape[0],
                    self.head_k_dim,
                    self.head_v_dim,
                    conv_input_non_spec.dtype,
                    conv_input_non_spec.device,
                )
                scratch_buffers = prefill_scratch.get(scratch_key)
            if use_fused_conv_post:
                assert conv_meta is not None
                assert non_spec_query_start_loc is not None
                assert non_spec_state_indices_tensor is not None
                assert has_initial_state is not None
                chunk_skip = attn_metadata.num_decodes if split_non_spec else 0
                tok_skip = num_decode_tokens if split_non_spec else 0
                bptr = conv_meta["batch_ptr"]
                optr = conv_meta["token_chunk_offset_ptr"]
                if bptr.device != conv_input_non_spec.device:
                    bptr = bptr.to(conv_input_non_spec.device)
                    optr = optr.to(conv_input_non_spec.device)
                prepared = fused_causal_conv1d_post_conv_prep(
                    x=conv_input_non_spec,
                    weight=conv_weights,
                    bias=self.conv1d.bias,
                    conv_states=conv_state,
                    cache_indices=non_spec_state_indices_tensor,
                    has_initial_state=has_initial_state,
                    query_start_loc=non_spec_query_start_loc,
                    batch_ptr=bptr[chunk_skip:],
                    token_chunk_offset_ptr=optr[chunk_skip:],
                    num_chunks=int(conv_meta["tot"]) - chunk_skip,
                    a=a_non_spec,
                    b=b_non_spec,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    num_k_heads=self.num_k_heads // self.tp_size,
                    head_k_dim=self.head_k_dim,
                    head_v_dim=self.head_v_dim,
                    activation=self.activation,
                    apply_l2norm=True,
                    output_g_exp=self.gdn_prefill_backend == "flashinfer",
                    out_tok_offset=tok_skip,
                    block_m=8,
                    _output_buffers=scratch_buffers,
                )
            else:
                if split_non_spec:
                    conv_output_prefill = mixed_qkv_non_spec[num_decode_tokens:]
                    a_prefill = a_non_spec[num_decode_tokens:]
                    b_prefill = b_non_spec[num_decode_tokens:]
                else:
                    conv_output_prefill = mixed_qkv_non_spec
                    a_prefill = a_non_spec
                    b_prefill = b_non_spec
                prepared = fused_post_conv_prep(
                    conv_output=conv_output_prefill,
                    a=a_prefill,
                    b=b_prefill,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    num_k_heads=self.num_k_heads // self.tp_size,
                    head_k_dim=self.head_k_dim,
                    head_v_dim=self.head_v_dim,
                    apply_l2norm=True,
                    output_g_exp=self.gdn_prefill_backend == "flashinfer",
                    _output_buffers=scratch_buffers,
                )
            if prefill_scratch is not None and scratch_buffers is None:
                prefill_scratch[scratch_key] = prepared
            (
                query_non_spec,
                key_non_spec,
                value_non_spec,
                g_non_spec,
                beta_non_spec,
            ) = prepared
            prepared_inputs = prefill_scratch is not None
            if not prepared_inputs:
                query_non_spec = query_non_spec.unsqueeze(0)
                key_non_spec = key_non_spec.unsqueeze(0)
                value_non_spec = value_non_spec.unsqueeze(0)
                g_non_spec = g_non_spec.unsqueeze(0)
                beta_non_spec = beta_non_spec.unsqueeze(0)
        else:
            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
                mixed_qkv_non_spec
            )
            g_non_spec = None
            beta_non_spec = None

        # 2. Recurrent attention

        # 2.1: Process the multi-query part
        if spec_sequence_masks is not None:
            core_attn_out_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a_spec,
                    b=b_spec,
                    dt_bias=self.dt_bias,
                    q=query_spec,
                    k=key_spec,
                    v=value_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_spec_decodes
                        + 1  # type: ignore[attr-defined]
                    ],
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=True,
                )
            )
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process non-spec-decode part
        strided_decode = (
            split_non_spec
            and self._is_sm120
            and self.tp_size == 1
            and self.num_k_heads == self.num_v_heads == 16
            and self.head_k_dim == self.head_v_dim == 128
            and mixed_qkv_non_spec is not None
            and ssm_state.dtype == mixed_qkv_non_spec.dtype == torch.bfloat16
            and mixed_qkv_non_spec.stride(-1) == 1
            and a.stride(-1) == b.stride(-1) == 1
            and core_attn_out.is_contiguous()
        )
        if split_non_spec:
            query_decode, key_decode, value_decode = (
                self.rearrange_mixed_qkv_flashinfer
                if strided_decode
                else self.rearrange_mixed_qkv
            )(mixed_qkv_non_spec[:num_decode_tokens])  # type: ignore[index]
            core_attn_out_decode, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=self.A_log,
                a=a[:num_decode_tokens],
                b=b[:num_decode_tokens],
                dt_bias=self.dt_bias,
                q=query_decode,
                k=key_decode,
                v=value_decode,
                initial_state=ssm_state,
                inplace_final_state=True,
                cu_seqlens=non_spec_query_start_loc[  # type: ignore[index]
                    : attn_metadata.num_decodes + 1
                ],
                ssm_state_indices=non_spec_state_indices_tensor,
                use_qk_l2norm_in_kernel=True,
                output=(
                    core_attn_out[:num_decode_tokens].unsqueeze(0)
                    if strided_decode
                    else None
                ),
            )
        else:
            core_attn_out_decode = None

        # 2.3: Process the remaining part (prefill chunk, or non-spec decode-only)
        prefill_in_place = False
        if attn_metadata.num_prefills > 0:
            # State indices, initial-state mask and cu_seqlens for the chunk
            # kernel are precomputed by the metadata builder (the prefill tail
            # when decodes are peeled off, else the full non-spec batch), so they
            # don't need to be re-derived per layer.
            prefill_state_indices = attn_metadata.prefill_state_indices
            prefill_has_initial_state = attn_metadata.prefill_has_initial_state
            assert prefill_state_indices is not None
            assert prefill_has_initial_state is not None
            if self.gdn_prefill_backend == "flashinfer":
                # Without spec decodes the prefill rows follow the peeled
                # decodes contiguously, so FlashInfer writes them straight
                # into core_attn_out. Spec batches scatter by token index.
                prefill_out = None
                if spec_sequence_masks is None:
                    prefill_out = core_attn_out[num_decode_tokens:num_actual_tokens]
                core_attn_out_non_spec, last_recurrent_state = (
                    self._forward_flashinfer_prefill(
                        query_non_spec,
                        key_non_spec,
                        value_non_spec,
                        g_non_spec,
                        beta_non_spec,
                        attn_metadata,
                        ssm_state=ssm_state,
                        conv_state=conv_state,
                        conv_input=conv_input_non_spec,
                        output=prefill_out,
                        prepared_inputs=prepared_inputs,
                    )
                )
                prefill_in_place = prefill_out is not None
            else:
                initial_state = gather_initial_states(
                    ssm_state, prefill_state_indices, prefill_has_initial_state
                )
                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = self.chunk_gated_delta_rule(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=attn_metadata.prefill_query_start_loc,
                    chunk_indices=attn_metadata.chunk_indices,
                    chunk_offsets=attn_metadata.chunk_offsets,
                    use_qk_l2norm_in_kernel=False,
                    aiter_prefill_metadata=attn_metadata.aiter_prefill_metadata,
                )
            # Init cache
            if last_recurrent_state is not None:
                scatter_states(ssm_state, last_recurrent_state, prefill_state_indices)

            if split_non_spec and prefill_in_place:
                core_attn_out[:num_decode_tokens] = core_attn_out_decode.squeeze(0)
            elif split_non_spec:
                # Stitch the peeled decode outputs in front of the prefill
                # outputs (decode-first order).
                core_attn_out_non_spec = torch.cat(
                    [core_attn_out_decode, core_attn_out_non_spec], dim=1
                )
        elif attn_metadata.num_decodes > 0:
            core_attn_out_non_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a,
                    b=b,
                    dt_bias=self.dt_bias,
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=non_spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_decodes
                        + 1  # type: ignore[attr-defined]
                    ],
                    ssm_state_indices=non_spec_state_indices_tensor,
                    use_qk_l2norm_in_kernel=True,
                )
            )
        else:
            core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
            core_attn_out.index_copy_(0, spec_token_indx, core_attn_out_spec.squeeze(0))
            core_attn_out.index_copy_(
                0, non_spec_token_indx, core_attn_out_non_spec.squeeze(0)
            )
        elif spec_sequence_masks is not None:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
        elif not prefill_in_place:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)

    def _forward_flashinfer_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
        *,
        ssm_state: torch.Tensor,
        conv_state: torch.Tensor,
        conv_input: torch.Tensor | None,
        output: torch.Tensor | None,
        prepared_inputs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """FlashInfer chunked prefill of the batch's prefill rows.

        Writes the output into ``output`` when given and exports the
        batch's internal prefill checkpoints. Returns the output and the
        rows' final states, or None when FlashInfer updated the cache in place.
        """
        has_initial_state = attn_metadata.prefill_has_initial_state
        state_indices = attn_metadata.prefill_state_indices
        assert has_initial_state is not None
        assert state_indices is not None
        plan = attn_metadata.flashinfer_checkpoint_plan
        indexed = (
            self._use_indexed_prefill_state
            and state_indices.numel() == attn_metadata.num_prefills
            and attn_metadata.spec_sequence_masks is None
            and q.dtype == torch.bfloat16
            and tuple(q.shape[-2:]) == (16, 128)
            and ssm_state.dtype == torch.bfloat16
            and tuple(ssm_state.shape[1:]) == (16, 128, 128)
            and tuple(ssm_state.stride()[1:]) == (16384, 128, 1)
            and state_indices.is_contiguous()
        )
        if indexed:
            # A captured graph must retain the device-side mask for replay.
            if (
                not attn_metadata.prefill_all_have_initial_state
                or torch.cuda.is_current_stream_capturing()
            ):
                zero_uninitialized_states(ssm_state, state_indices, has_initial_state)
            initial_state = ssm_state
        else:
            initial_state = gather_initial_states(
                ssm_state, state_indices, has_initial_state
            )

        core_out, final_state = fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=attn_metadata.prefill_query_start_loc,
            use_qk_l2norm_in_kernel=False,
            output=output,
            state_checkpoints=plan.states if plan is not None else None,
            checkpoint_cu_starts=plan.cu_starts if plan is not None else None,
            checkpoint_every_n_tokens=plan.every_n_tokens if plan is not None else 0,
            state_indices=state_indices if indexed else None,
            prepared_inputs=prepared_inputs,
        )
        # Indexed FlashInfer already wrote the live state into its cache slot.
        if indexed:
            final_state = None
        if plan is None:
            return core_out, final_state
        assert attn_metadata.checkpoint is not None
        assert conv_input is not None
        plan.export(
            conv_input, conv_state, ssm_state, attn_metadata.checkpoint.state_indices
        )
        return core_out, final_state

    def _get_flashinfer_gdn_w_ba(self) -> torch.Tensor | None:
        """Build the dense ``[hidden, 2 * local_v_heads]`` b/a weight view."""
        if self.gqa_interleaved_layout:
            # Qwen3-Next stores b/a interleaved by GQA group.  The fused API
            # consumes all beta columns followed by all decay columns; keep
            # the existing path for that layout until a matching reorder is
            # added.
            return None

        weight = self.in_proj_ba.weight
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            return None

        local_heads = self.num_v_heads // self.tp_size
        source_key = (
            weight.data_ptr(),
            tuple(weight.shape),
            tuple(weight.stride()),
            str(weight.device),
            weight.dtype,
            self.tp_rank,
            self.disable_tp_for_ba_proj,
        )
        if self._flashinfer_gdn_w_ba_key == source_key:
            return self._flashinfer_gdn_w_ba

        source_weight = weight.detach()
        if self.disable_tp_for_ba_proj:
            if weight.shape != (2 * self.num_v_heads, self.hidden_size):
                return None
            start = self.tp_rank * local_heads
            with torch.no_grad():
                source_weight = torch.cat(
                    (
                        source_weight[start : start + local_heads],
                        source_weight[
                            self.num_v_heads + start : self.num_v_heads
                            + start
                            + local_heads
                        ],
                    ),
                    dim=0,
                )
        elif weight.shape != (2 * local_heads, self.hidden_size):
            return None

        with torch.no_grad():
            self._flashinfer_gdn_w_ba = source_weight.t().contiguous()
        self._flashinfer_gdn_w_ba_key = source_key
        return self._flashinfer_gdn_w_ba

    def _get_flashinfer_gdn_conv_bias(
        self, conv_weight: torch.Tensor
    ) -> torch.Tensor | None:
        """Return a dense BF16 conv bias, materializing zero for bias-free GDN."""
        bias = self.conv1d.bias
        if bias is None:
            bias_key = (
                str(conv_weight.device),
                conv_weight.dtype,
                conv_weight.size(0),
            )
            if self._flashinfer_gdn_conv_bias_key != bias_key:
                self._flashinfer_gdn_conv_bias = torch.zeros(
                    conv_weight.size(0),
                    dtype=conv_weight.dtype,
                    device=conv_weight.device,
                )
                self._flashinfer_gdn_conv_bias_key = bias_key
            return self._flashinfer_gdn_conv_bias

        if bias.dtype != torch.bfloat16 or bias.numel() != conv_weight.size(0):
            return None
        return bias.detach().reshape(-1).contiguous()

    def _try_flashinfer_gdn_decode(
        self,
        hidden_states: torch.Tensor,
        mixed_qkv: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> bool:
        """Run FlashInfer's specialized Qwen GDN decode when its contract fits."""
        if not (
            self._is_sm120
            and not self.gqa_interleaved_layout
            and self.head_k_dim == self.head_v_dim == 128
        ):
            return False

        # The specialized SM120 implementation currently consumes an FP32
        # recurrent-state pool.  BF16 cache mode remains on the existing FLA
        # path; converting a paged state pool for every layer would erase the
        # launch-fusion win and would change the cache's numerical contract.
        ssm_state = self.kv_cache[1]
        if ssm_state.dtype != torch.float32:
            logger.info_once(
                "FlashInfer fused GDN decode is available on SM120 but is "
                "disabled because the Mamba SSM cache is %s; use "
                "--mamba-ssm-cache-dtype float32 to enable it.",
                ssm_state.dtype,
            )
            return False

        fused_decode, fused_decode_supported = _get_flashinfer_gdn_decode_ops()
        if fused_decode is None or fused_decode_supported is None:
            return False

        num_actual_tokens = attn_metadata.num_actual_tokens
        state_indices = attn_metadata.non_spec_state_indices_tensor
        if (
            num_actual_tokens <= 0
            or hidden_states.ndim != 2
            or hidden_states.shape[0] < num_actual_tokens
            or mixed_qkv.shape[0] < num_actual_tokens
            or state_indices is None
            or state_indices.shape[0] < num_actual_tokens
        ):
            return False

        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_state_len = self.conv_kernel_size - 1
        local_conv_dim = self.conv1d.weight.size(0)
        if (
            conv_state.shape[1] != local_conv_dim
            or conv_state.shape[2] < conv_state_len
        ):
            return False
        # Speculative decoding reserves extra rolling-state columns.  The
        # non-spec one-token update uses only the ordinary width-1 prefix, and
        # this view preserves the extra columns for a later spec step.
        conv_state = conv_state[..., :conv_state_len]
        if is_conv_state_dim_first() and conv_state.stride(1) != conv_state_len:
            # A DS pool with speculative columns is strided by the full
            # reserved width and is not one of FlashInfer's dense layouts.
            return False

        conv_weight = self.conv1d.weight.detach().view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        if conv_weight.dtype != torch.bfloat16:
            return False
        conv_weight = conv_weight.contiguous()
        conv_bias = self._get_flashinfer_gdn_conv_bias(conv_weight)
        w_ba = self._get_flashinfer_gdn_w_ba()
        if conv_bias is None or w_ba is None:
            return False
        if self.A_log.dtype != torch.float32 or self.dt_bias.dtype != torch.bfloat16:
            return False
        if (
            hidden_states.dtype != torch.bfloat16
            or mixed_qkv.dtype != torch.bfloat16
            or conv_state.dtype != torch.bfloat16
            or state_indices.dtype != torch.int32
            or core_attn_out.dtype != torch.bfloat16
        ):
            return False

        batch_size = num_actual_tokens
        conv_layout = "DS" if is_conv_state_dim_first() else "SD"
        try:
            supported = fused_decode_supported(
                batch_size=batch_size,
                hidden_size=self.hidden_size,
                n_ba=w_ba.shape[1],
                qkv_dim=mixed_qkv.shape[1],
                num_qk_heads=self.num_k_heads // self.tp_size,
                num_v_heads=self.num_v_heads // self.tp_size,
                head_dim=self.head_k_dim,
                conv_width=self.conv_kernel_size,
                conv_state_len=conv_state_len,
                device=hidden_states.device,
                conv_state_layout=conv_layout,
            )
        except Exception:
            logger.warning_once(
                "FlashInfer fused GDN decode capability probing failed; "
                "falling back to the vLLM FLA decode path.",
            )
            return False
        if not supported:
            return False

        try:
            fused_decode(
                hidden_states=hidden_states[:num_actual_tokens],
                w_ba=w_ba,
                mixed_qkv=mixed_qkv[:num_actual_tokens],
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                conv_state=conv_state,
                A_log=self.A_log.detach(),
                dt_bias=self.dt_bias.detach(),
                scale=self.head_k_dim**-0.5,
                ssm_state=ssm_state,
                state_indices=state_indices[:num_actual_tokens],
                use_qk_l2norm=True,
                out=core_attn_out[:num_actual_tokens].unsqueeze(1),
            )
        except Exception:
            logger.warning_once(
                "FlashInfer fused GDN decode execution failed; falling back "
                "to the vLLM FLA decode path.",
            )
            return False

        logger.info_once(
            "Using FlashInfer fused GDN decode kernel on SM120 "
            "(hidden=%d, n_ba=%d, qkv_dim=%d, batch=%d).",
            self.hidden_size,
            w_ba.shape[1],
            mixed_qkv.shape[1],
            batch_size,
        )
        return True

    def _try_flashinfer_gdn_mtp_decode(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> bool:
        """Use FlashInfer's optimized recurrence for uniform spec decode.

        FlashInfer's fused decode-step API is intentionally single-token.  A
        speculative verification batch must first run the causal convolution,
        then process all draft tokens from the same request in order.  The
        FlashInfer MTP kernel is the matching optimized recurrence for that
        phase; irregular or padded batches stay on vLLM's FLA implementation.
        """
        if not (
            self._is_sm120
            and not self.gqa_interleaved_layout
            and self.head_k_dim == self.head_v_dim == 128
            and self.kv_cache[1].dtype == torch.float32
        ):
            return False

        mtp_decode = _get_flashinfer_gdn_mtp_op()
        if mtp_decode is None:
            return False

        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens
        batch_size = attn_metadata.num_spec_decodes
        if (
            state_indices is None
            or cu_seqlens is None
            or num_accepted_tokens is None
            or batch_size <= 0
        ):
            return False

        # The FlashInfer MTP kernel has a fixed T interface.  Only use it when
        # every active speculative request contributes the full draft window;
        # the existing FLA path handles variable-length/padded captures.
        seq_len = state_indices.shape[1]
        num_tokens = batch_size * seq_len
        if (
            seq_len <= 1
            or attn_metadata.num_spec_decode_tokens != num_tokens
            or mixed_qkv.shape[0] < num_tokens
            or b.shape[0] < num_tokens
            or a.shape[0] < num_tokens
            or core_attn_out.shape[0] < num_tokens
            or state_indices.shape[0] < batch_size
            or cu_seqlens.shape[0] < batch_size + 1
        ):
            return False

        # Keep the convolution semantics identical to the existing MTP path.
        # It updates the rolling conv state once per request and returns the
        # activated q/k/v stream consumed by the recurrent kernel.
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weights = self.conv1d.weight.detach().view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        conv_bias = None if self.conv1d.bias is None else self.conv1d.bias.detach()
        active_state_indices = state_indices[:batch_size, :seq_len]
        active_cu_seqlens = cu_seqlens[: batch_size + 1]
        active_num_accepted = num_accepted_tokens[:batch_size]
        conv_output = causal_conv1d_update(
            mixed_qkv[:num_tokens],
            conv_state,
            conv_weights,
            conv_bias,
            self.activation,
            conv_state_indices=active_state_indices[:, 0],
            num_accepted_tokens=active_num_accepted,
            query_start_loc=active_cu_seqlens,
            max_query_len=seq_len,
            validate_data=False,
        )
        query, key, value = self.rearrange_mixed_qkv_flashinfer(conv_output)
        query = query.reshape(
            batch_size, seq_len, self.num_k_heads // self.tp_size, self.head_k_dim
        )
        key = key.reshape(
            batch_size, seq_len, self.num_k_heads // self.tp_size, self.head_k_dim
        )
        value = value.reshape(
            batch_size,
            seq_len,
            self.num_v_heads // self.tp_size,
            self.head_v_dim,
        )
        a = a[:num_tokens].reshape(
            batch_size, seq_len, self.num_v_heads // self.tp_size
        )
        b = b[:num_tokens].reshape(
            batch_size, seq_len, self.num_v_heads // self.tp_size
        )

        # vLLM's FLA kernel selects the state after the already-accepted
        # prefix, i.e. state_indices[i, num_accepted_tokens[i] - 1].
        initial_token = (active_num_accepted - 1).clamp(0, seq_len - 1).view(-1, 1)
        initial_state_indices = active_state_indices.gather(1, initial_token).view(-1)
        output = core_attn_out[:num_tokens].reshape(
            batch_size,
            seq_len,
            self.num_v_heads // self.tp_size,
            self.head_v_dim,
        )
        used_flashinfer = True
        try:
            mtp_decode(
                q=query,
                k=key,
                v=value,
                initial_state=self.kv_cache[1],
                initial_state_indices=initial_state_indices,
                A_log=self.A_log.detach(),
                a=a,
                dt_bias=self.dt_bias.detach(),
                b=b,
                scale=self.head_k_dim**-0.5,
                output=output,
                ssm_state_indices=active_state_indices,
                disable_state_update=False,
                use_qk_l2norm=True,
            )
        except Exception:
            # The conv state has already been advanced.  Fall back only to
            # the recurrent FLA kernel over the post-conv tensors; re-running
            # the general path would advance the conv state twice.
            logger.warning_once(
                "FlashInfer GDN MTP decode execution failed; falling back "
                "to the vLLM FLA MTP recurrence.",
            )
            used_flashinfer = False
            fallback_out, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=self.A_log,
                a=a.reshape(num_tokens, -1),
                b=b.reshape(num_tokens, -1),
                dt_bias=self.dt_bias,
                q=query.reshape(1, num_tokens, query.shape[2], query.shape[3]),
                k=key.reshape(1, num_tokens, key.shape[2], key.shape[3]),
                v=value.reshape(1, num_tokens, value.shape[2], value.shape[3]),
                initial_state=self.kv_cache[1],
                inplace_final_state=True,
                cu_seqlens=active_cu_seqlens,
                ssm_state_indices=active_state_indices,
                num_accepted_tokens=active_num_accepted,
                use_qk_l2norm_in_kernel=True,
            )
            core_attn_out[:num_tokens] = fallback_out.squeeze(0)

        if used_flashinfer:
            logger.info_once(
                "Using FlashInfer GDN MTP decode kernel on SM120 "
                "(hidden=%d, batch=%d, tokens/request=%d).",
                self.hidden_size,
                batch_size,
                seq_len,
            )
        return True

    def _forward_core_decode_aiter(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        z_out: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ):
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        mixed_qkv_non_spec, b, a = (
            gdn_aiter_fused_reshape_causal_conv1d_update_single_token(
                qkvz,
                attn_metadata.num_actual_tokens,
                self.num_k_heads // self.tp_size,
                self.num_v_heads // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
                ba,
                z_out,
                core_attn_out,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=non_spec_state_indices_tensor[  # type: ignore[index]
                    : attn_metadata.num_actual_tokens
                ],
                validate_data=True,
                qkvz_layout=self.qkvz_layout,
            )
        )

        # 2. Recurrent attention
        gdn_aiter_fused_rearrange_sigmoid_gated_delta_rule(
            A_log=self.A_log,
            a=a,
            b=b,
            dt_bias=self.dt_bias,
            qkv=mixed_qkv_non_spec,
            key_dim=self.key_dim // self.tp_size,
            value_dim=self.value_dim // self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            initial_state=ssm_state,
            inplace_final_state=True,
            cu_seqlens=non_spec_query_start_loc[: attn_metadata.num_decodes + 1],  # type: ignore[index]
            ssm_state_indices=non_spec_state_indices_tensor,
            use_qk_l2norm_in_kernel=True,
            core_attn_out=core_attn_out.reshape(-1),
        )

    def _forward_core_decode_non_spec(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ):
        """Core attention computation with a packed non-spec decode fast path."""
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        mixed_qkv_non_spec = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],  # type: ignore[index]
            validate_data=False,
        )
        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv_non_spec,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=ssm_state,
            out=out_buf,
            ssm_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],  # type: ignore[index]
            use_qk_l2norm_in_kernel=True,
        )
        return

    def _forward_core_decode_spec_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> None:
        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens
        assert state_indices is not None
        assert cu_seqlens is not None
        assert num_accepted_tokens is not None

        num_requests = attn_metadata.num_spec_decodes
        num_actual_tokens = attn_metadata.num_actual_tokens
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        mixed_qkv = causal_conv1d_update(
            mixed_qkv[:num_actual_tokens],
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=state_indices[:num_requests, 0],
            num_accepted_tokens=num_accepted_tokens[:num_requests],
            query_start_loc=cu_seqlens[: num_requests + 1],
            max_query_len=state_indices.size(1),
            validate_data=False,
        )
        self._forward_core_decode_spec_post_conv_fused_norm(
            mixed_qkv=mixed_qkv,
            b=b[:num_actual_tokens],
            a=a[:num_actual_tokens],
            output_gate=output_gate[:num_actual_tokens],
            core_attn_out=core_attn_out[:num_actual_tokens],
            attn_metadata=attn_metadata,
        )

    def _forward_core_decode_spec_post_conv_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> None:
        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens
        assert state_indices is not None
        assert cu_seqlens is not None
        assert num_accepted_tokens is not None

        num_requests = attn_metadata.num_spec_decodes
        fused_mtp_decode_impl()(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state_indices=state_indices[:num_requests],
            cu_seqlens=cu_seqlens[: num_requests + 1],
            num_accepted_tokens=num_accepted_tokens[:num_requests],
            state=self.kv_cache[1],
            output_gate=output_gate,
            norm_weight=self.norm.weight,
            out=core_attn_out,
            scale=self.head_k_dim**-0.5,
            norm_eps=self.layer_norm_epsilon,
            output_gate_activation=self.norm.activation,
        )

    def _forward_core_fused_norm_packed(
        self,
        mixed_qkvz: torch.Tensor,
        ba: torch.Tensor,
        core_attn_out: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkvz[:, :qkv_size], 0)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)
        mixed_qkv, output_gate_flat = mixed_qkvz.split(
            [qkv_size, self.value_dim // self.tp_size], dim=-1
        )
        output_gate = output_gate_flat.reshape(
            output_gate_flat.size(0), -1, self.head_v_dim
        )
        b, a = self.split_ba(ba)
        self._forward_core_fused_norm(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            output_gate=output_gate,
            core_attn_out=core_attn_out,
            hidden_states=hidden_states,
        )

    def _can_use_fused_gdn_mtp_decode(
        self, attn_metadata: GDNAttentionMetadata
    ) -> bool:
        state_indices = attn_metadata.spec_state_indices_tensor
        return (
            attn_metadata.spec_sequence_masks is not None
            and attn_metadata.num_decodes == 0
            and attn_metadata.num_spec_decodes > 0
            and self.kv_cache[1].dtype in FUSED_GDN_STATE_DTYPES
            and self.gdn_decode_kernel == "cuda"
            and self.num_v_heads % self.num_k_heads == 0
            and self.num_v_heads // self.num_k_heads in (1, 2, 3, 4, 8)
            and state_indices is not None
            and state_indices.size(1) <= MAX_FUSED_GDN_MTP_TOKENS
            and supports_fused_mtp_decode()
        )

    def _rms_norm_gated_cuda(
        self,
        x: torch.Tensor,
        output_gate: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
            layer_norm_fwd,
        )

        x_shape = x.shape
        assert output_gate.shape == x_shape
        assert out.shape == x_shape
        x_2d = x.reshape(-1, x_shape[-1])
        output_gate_2d = output_gate.reshape(-1, x_shape[-1])
        out_2d = out.reshape(-1, x_shape[-1])
        assert x_2d.stride(-1) == 1
        assert output_gate_2d.stride(-1) == 1
        assert out_2d.stride(-1) == 1
        layer_norm_fwd(
            x_2d,
            self.norm.weight.contiguous(),
            self.norm.bias,
            self.norm.eps,
            z=output_gate_2d,
            out=out_2d,
            group_size=(
                x_shape[-1] if self.norm.group_size is None else self.norm.group_size
            ),
            norm_before_gate=self.norm.norm_before_gate,
            is_rms_norm=True,
            activation=self.norm.activation,
        )

    def _forward_core_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)
        if not (
            attn_metadata.spec_sequence_masks is not None
            and attn_metadata.num_prefills == 0
            and self._is_sm120
        ) and self._can_use_fused_gdn_mtp_decode(attn_metadata):
            self._forward_core_decode_spec_fused_norm(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                output_gate=output_gate,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )
            return

        # The fused CUDA MTP kernel is useful on generic CUDA devices, but it
        # is slower than the SM120 FlashInfer/FLA route for Qwen3.5.  The
        # latter is selected inside _forward_core (and is also the route used
        # by the pre-fused implementation), so keep SM120 on that path.
        self._forward_core(
            mixed_qkv=mixed_qkv,
            b=b.contiguous(),
            a=a.contiguous(),
            core_attn_out=core_attn_out,
            hidden_states=hidden_states,
        )
        num_actual_tokens = attn_metadata.num_actual_tokens
        self._rms_norm_gated_cuda(
            core_attn_out[:num_actual_tokens],
            output_gate[:num_actual_tokens],
            core_attn_out[:num_actual_tokens],
        )


@eager_break_during_capture
def qwen_gdn_attention_core(
    qkv_or_qkvz: torch.Tensor,
    b_or_ba: torch.Tensor,
    a_or_z_out: torch.Tensor,
    core_attn_out: torch.Tensor,
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
    use_aiter: bool = False,
) -> None:
    """Custom op dispatching to _forward_core or _forward_core_rocm.

    Handles conv1d + recurrent attention only; input/output projections
    are performed by the caller.

    When ``use_aiter=False`` (standard path):
        qkv_or_qkvz is [q, k, v], b_or_ba is b, a_or_z_out is a (read-only).
    When ``use_aiter=True`` (AITER Triton path, ROCm only):
        qkv_or_qkvz is [q, k, v, z], b_or_ba is [b, a], a_or_z_out is the
        z output buffer (mutated in-place).

    ``core_attn_out`` is always mutated in-place.
    """
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    if use_aiter:
        self._forward_core_rocm(
            qkvz=qkv_or_qkvz,
            ba=b_or_ba,
            z_out=a_or_z_out,
            core_attn_out=core_attn_out,
        )
    else:
        self._forward_core(
            mixed_qkv=qkv_or_qkvz,
            b=b_or_ba,
            a=a_or_z_out,
            core_attn_out=core_attn_out,
            hidden_states=hidden_states,
        )


def gdn_attention_core_fake(
    qkv_or_qkvz: torch.Tensor,
    b_or_ba: torch.Tensor,
    a_or_z_out: torch.Tensor,
    core_attn_out: torch.Tensor,
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
    use_aiter: bool = False,
) -> None:
    """Fake implementation for torch.compile."""
    return


direct_register_custom_op(
    op_name="qwen_gdn_attention_core",
    op_func=qwen_gdn_attention_core,
    mutates_args=["a_or_z_out", "core_attn_out"],
)


@eager_break_during_capture
def qwen_gdn_attention_core_fused_norm_packed(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward_core_fused_norm_packed(
        mixed_qkvz=mixed_qkvz,
        ba=ba,
        core_attn_out=core_attn_out,
        hidden_states=hidden_states,
    )


def gdn_attention_core_fused_norm_packed_fake(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    return


direct_register_custom_op(
    op_name="qwen_gdn_attention_core_fused_norm_packed",
    op_func=qwen_gdn_attention_core_fused_norm_packed,
    mutates_args=["core_attn_out"],
)
