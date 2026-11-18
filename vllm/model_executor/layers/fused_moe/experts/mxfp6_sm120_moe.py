# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped MXFP6/MXFP8 MoE experts for the optional SM120 backend."""

import importlib
from dataclasses import dataclass
from math import prod
from typing import Literal

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)


def _prepare_qwen35_moe_graph_cache(vllm_config):
    if not isinstance(vllm_config.additional_config, dict):
        vllm_config.additional_config = {}
    vllm_config.additional_config["mxfp6_sm120_moe_graph"] = (
        "qwen35_batch_dispatch_v5_owned_output_canonical_op"
    )
    if envs.VLLM_QWEN3_5_FUSED_AR_NORM:
        from vllm.model_executor.layers.fused_moe.experts.mxfp6_sm120_moe_ar_norm import (  # noqa: E501
            prepare_compiled_ar_norm,
        )

        prepare_compiled_ar_norm(vllm_config)


def _qwen35_moe_schedule(
    num_tokens: int,
) -> Literal["small_batch", "grouped", "generic"]:
    if 1 <= num_tokens <= 4:
        return "small_batch"
    if 5 <= num_tokens <= 96:
        return "grouped"
    return "generic"


def _import_mxfp6():
    return importlib.import_module("mxfp6")


def _has_qwen35_grouped_moe(mxfp6) -> bool:
    return all(
        hasattr(mxfp6, name)
        for name in (
            "Qwen35GroupedWorkspace",
            "qwen35_grouped_moe_out",
            "qwen35_grouped_workspace_shapes",
        )
    )


def is_mxfp6_sm120_moe_available() -> bool:
    if not current_platform.is_cuda() or not current_platform.is_device_capability(120):
        return False
    try:
        mxfp6 = _import_mxfp6()
        required = (
            "load_library",
            "pack_scales",
            "quantize_mxfp8_logical",
            "route_mxfp8_out",
            "grouped_gemm_w6a8_out",
            "silu_and_mul_mxfp8_grouped",
            "moe_reduce_out",
        )
        if not all(hasattr(mxfp6, name) for name in required):
            return False
        mxfp6.load_library()
        return True
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


def supports_sm120_moe(moe: FusedMoEConfig) -> bool:
    """Check the original kernel's format and shape requirements."""
    parallel = moe.moe_parallel_config
    if (
        moe.in_dtype not in (torch.float16, torch.bfloat16)
        or moe.activation != MoEActivation.SILU
        or moe.has_bias
        or moe.swiglu_limit is not None
        or moe.swiglu_alpha is not None
        or moe.swiglu_beta is not None
        or moe.hidden_dim <= 0
        or moe.hidden_dim % 128
        or moe.intermediate_size_per_partition <= 0
        or moe.intermediate_size_per_partition % 128
        or not 1 <= moe.num_local_experts <= 257
        or parallel.use_batched_activation_format
    ):
        return False
    return is_mxfp6_sm120_moe_available()


def _mxfp6_sm120_quantize_mxfp8_impl(
    input: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _import_mxfp6().quantize_mxfp8_logical(input)


def _mxfp6_sm120_quantize_mxfp8_fake(
    input: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.empty_like(input, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        (input.shape[0], input.shape[1] // 32),
        dtype=torch.uint8,
        device=input.device,
    )
    return values, scales


direct_register_custom_op(
    op_name="mxfp6_sm120_quantize_mxfp8",
    op_func=_mxfp6_sm120_quantize_mxfp8_impl,
    mutates_args=[],
    fake_impl=_mxfp6_sm120_quantize_mxfp8_fake,
)


def mxfp6_sm120_quantize_mxfp8(
    input: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an activation with row-major per-32 UE8M0 scales."""
    return torch.ops.vllm.mxfp6_sm120_quantize_mxfp8(input)


def _mxfp6_sm120_route_impl(
    permuted_activation: torch.Tensor,
    activation: torch.Tensor,
    logical_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _import_mxfp6().route_mxfp8_out(
        activation,
        logical_scales,
        topk_ids,
        expert_map,
        local_experts,
        permuted_activation,
    )


def _mxfp6_sm120_route_fake(
    permuted_activation: torch.Tensor,
    activation: torch.Tensor,
    logical_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del permuted_activation, logical_scales, expert_map
    routes = activation.shape[0] * topk_ids.shape[1]
    scale_rows = routes + local_experts * 127
    packed_scales = torch.empty(
        scale_rows * (activation.shape[1] // 32),
        dtype=torch.uint8,
        device=activation.device,
    )
    expert_offsets = torch.empty(
        local_experts + 1,
        dtype=torch.int64,
        device=activation.device,
    )
    scale_offsets = torch.empty_like(expert_offsets)
    inverse_permutation = torch.empty(
        routes,
        dtype=torch.int32,
        device=activation.device,
    )
    return (
        packed_scales,
        expert_offsets,
        scale_offsets,
        inverse_permutation,
    )


direct_register_custom_op(
    op_name="mxfp6_sm120_route",
    op_func=_mxfp6_sm120_route_impl,
    mutates_args=["permuted_activation"],
    fake_impl=_mxfp6_sm120_route_fake,
)


def mxfp6_sm120_route(
    permuted_activation: torch.Tensor,
    activation: torch.Tensor,
    logical_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route MXFP8 rows and directly produce grouped CUTLASS scales."""
    return torch.ops.vllm.mxfp6_sm120_route(
        permuted_activation,
        activation,
        logical_scales,
        topk_ids,
        expert_map,
        local_experts,
    )


def _mxfp6_sm120_grouped_gemm_impl(
    output: torch.Tensor,
    activation: torch.Tensor,
    packed_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    scale_offsets: torch.Tensor,
) -> None:
    mxfp6 = _import_mxfp6()
    mxfp6.grouped_gemm_w6a8_out(
        output,
        activation,
        packed_scales,
        weight,
        weight_scales,
        expert_offsets,
        scale_offsets,
    )


def _mxfp6_sm120_grouped_gemm_fake(
    output: torch.Tensor,
    activation: torch.Tensor,
    packed_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    scale_offsets: torch.Tensor,
) -> None:
    del output, activation, packed_scales, weight, weight_scales
    del expert_offsets, scale_offsets


direct_register_custom_op(
    op_name="mxfp6_sm120_grouped_gemm",
    op_func=_mxfp6_sm120_grouped_gemm_impl,
    mutates_args=["output"],
    fake_impl=_mxfp6_sm120_grouped_gemm_fake,
)


def mxfp6_sm120_grouped_gemm(
    output: torch.Tensor,
    activation: torch.Tensor,
    packed_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    scale_offsets: torch.Tensor,
) -> None:
    """Run a native grouped W6A8 GEMM with routed packed scales."""
    torch.ops.vllm.mxfp6_sm120_grouped_gemm(
        output,
        activation,
        packed_scales,
        weight,
        weight_scales,
        expert_offsets,
        scale_offsets,
    )


def _mxfp6_sm120_silu_grouped_gemm_impl(
    output: torch.Tensor,
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    scale_offsets: torch.Tensor,
) -> None:
    mxfp6 = _import_mxfp6()
    activation, scales, scale_offsets = mxfp6.silu_and_mul_mxfp8_grouped(
        gate_up, expert_offsets, scale_offsets
    )
    mxfp6.grouped_gemm_w6a8_out(
        output,
        activation,
        scales,
        weight,
        weight_scales,
        expert_offsets,
        scale_offsets,
    )


def _mxfp6_sm120_silu_grouped_gemm_fake(
    output: torch.Tensor,
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    scale_offsets: torch.Tensor,
) -> None:
    del output, gate_up, weight, weight_scales
    del expert_offsets, scale_offsets


direct_register_custom_op(
    op_name="mxfp6_sm120_silu_grouped_gemm",
    op_func=_mxfp6_sm120_silu_grouped_gemm_impl,
    mutates_args=["output"],
    fake_impl=_mxfp6_sm120_silu_grouped_gemm_fake,
)


def mxfp6_sm120_silu_grouped_gemm(
    output: torch.Tensor,
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    scale_offsets: torch.Tensor,
) -> None:
    """Fuse SiLU-and-mul quantization with the second grouped W6A8 GEMM."""
    torch.ops.vllm.mxfp6_sm120_silu_grouped_gemm(
        output,
        gate_up,
        weight,
        weight_scales,
        expert_offsets,
        scale_offsets,
    )


def _mxfp6_sm120_reduce_impl(
    output: torch.Tensor,
    routed_output: torch.Tensor,
    topk_weights: torch.Tensor,
    inverse_permutation: torch.Tensor,
) -> None:
    _import_mxfp6().moe_reduce_out(
        output,
        routed_output,
        topk_weights,
        inverse_permutation,
    )


def _mxfp6_sm120_reduce_fake(
    output: torch.Tensor,
    routed_output: torch.Tensor,
    topk_weights: torch.Tensor,
    inverse_permutation: torch.Tensor,
) -> None:
    del output, routed_output, topk_weights, inverse_permutation


direct_register_custom_op(
    op_name="mxfp6_sm120_reduce",
    op_func=_mxfp6_sm120_reduce_impl,
    mutates_args=["output"],
    fake_impl=_mxfp6_sm120_reduce_fake,
)


def mxfp6_sm120_reduce(
    output: torch.Tensor,
    routed_output: torch.Tensor,
    topk_weights: torch.Tensor,
    inverse_permutation: torch.Tensor,
) -> None:
    """Reduce routed rows using only the independent mxfp6-sm120 package."""
    torch.ops.vllm.mxfp6_sm120_reduce(
        output,
        routed_output,
        topk_weights,
        inverse_permutation,
    )


def _qwen35_grouped_moe_impl(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
) -> None:
    mxfp6 = _import_mxfp6()
    workspace = mxfp6.Qwen35GroupedWorkspace.from_storage(
        output, workspace13, workspace2
    )
    mxfp6.qwen35_grouped_moe_out(
        workspace,
        output,
        hidden_states,
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
    )


def _qwen35_grouped_moe_fake(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
) -> None:
    pass


direct_register_custom_op(
    op_name="mxfp6_sm120_qwen35_grouped_moe",
    op_func=_qwen35_grouped_moe_impl,
    mutates_args=["output", "workspace13", "workspace2"],
    fake_impl=_qwen35_grouped_moe_fake,
)


@dataclass(frozen=True)
class _Qwen35MoeSmallBatchWorkspace:
    padded_hidden_states: torch.Tensor
    quantized: torch.Tensor
    input_scales: torch.Tensor
    routed_logits: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    shared_gate: torch.Tensor
    w1_partial: torch.Tensor
    activation: torch.Tensor
    activation_scales: torch.Tensor
    w2_partial: torch.Tensor | None
    output: torch.Tensor


@dataclass(frozen=True)
class _Qwen35MoeSmallBatchState:
    combined_gate: torch.Tensor
    w1: torch.Tensor
    w1_scales: torch.Tensor
    w2: torch.Tensor
    w2_scales: torch.Tensor
    workspaces: dict[int, _Qwen35MoeSmallBatchWorkspace]


def _qwen35_moe_small_batch(
    state: _Qwen35MoeSmallBatchState,
    hidden_states: torch.Tensor,
):
    import mxfp6

    tokens = hidden_states.shape[0]
    padded_tokens = 1 << (tokens - 1).bit_length()
    workspace = state.workspaces[padded_tokens]
    if tokens == padded_tokens:
        kernel_input = hidden_states
    else:
        workspace.padded_hidden_states[:tokens].copy_(hidden_states)
        kernel_input = workspace.padded_hidden_states

    logger.info_once("Executing Qwen3.5-35B TP2 MXFP6 fused small-batch schedule")
    mxfp6.qwen35_router_quant_out(
        workspace.quantized,
        workspace.input_scales,
        workspace.routed_logits,
        workspace.topk_weights,
        workspace.topk_ids,
        workspace.shared_gate,
        kernel_input,
        state.combined_gate,
        renormalize=True,
    )
    mxfp6.qwen35_w1_splitk_silu_mxfp8_out(
        workspace.activation,
        workspace.activation_scales,
        workspace.w1_partial,
        workspace.quantized,
        workspace.input_scales,
        state.w1,
        state.w1_scales,
        workspace.topk_ids,
    )
    if padded_tokens == 1:
        assert workspace.w2_partial is not None
        mxfp6.qwen35_w2_splitk_reduce_out(
            workspace.output,
            workspace.w2_partial,
            workspace.activation,
            workspace.activation_scales,
            state.w2,
            state.w2_scales,
            workspace.topk_ids,
            workspace.topk_weights,
            workspace.shared_gate,
        )
    else:
        mxfp6.array_gemm_w6a8_reduce_out(
            workspace.output,
            workspace.activation,
            workspace.activation_scales,
            state.w2,
            state.w2_scales,
            workspace.topk_ids,
            workspace.topk_weights,
            workspace.shared_gate,
            use_packed_vector_loads=padded_tokens == 4,
        )
    # The kernel writes a persistent runner-owned workspace.  Returning a
    # graph-owned tensor prevents Inductor from reusing that scratch view as
    # an intermediate across opaque MoE calls.
    return workspace.output[:tokens].clone()


def _qwen35_grouped_workspace(hidden_states: torch.Tensor):
    import mxfp6

    tokens, hidden_size = hidden_states.shape
    workspace13_shape, workspace2_shape = mxfp6.qwen35_grouped_workspace_shapes(tokens)
    common_size = max(prod(workspace13_shape), tokens * hidden_size)
    common, workspace2 = current_workspace_manager().get_simultaneous(
        ((common_size,), torch.bfloat16),
        (workspace2_shape, torch.bfloat16),
    )
    output = _resize_cache(common, (tokens, hidden_size))
    workspace13 = _resize_cache(common, workspace13_shape)
    workspace = mxfp6.Qwen35GroupedWorkspace.from_storage(
        output,
        workspace13,
        workspace2,
    )
    return workspace, output


class Mxfp6Sm120MoERunner(MoERunner):
    """MoE runner with optional package-owned Qwen3.5 fast paths."""

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        state = getattr(self, "_mxfp6_sm120_qwen35_small_batch_state", None)
        schedule = _qwen35_moe_schedule(hidden_states.shape[0])
        if (
            state is not None
            and hidden_states.shape[1] == 2048
            and schedule == "small_batch"
        ):
            return _qwen35_moe_small_batch(state, hidden_states)
        if (
            state is not None
            and hidden_states.shape[1] == 2048
            and schedule == "grouped"
            and shared_experts_input is not None
            and self.shared_experts is not None
        ):
            import mxfp6

            logger.info_once(
                "Executing Qwen3.5-35B TP2 MXFP6 indirect grouped schedule"
            )
            self.routed_experts._ensure_moe_quant_config_init()

            # Launch shared experts before routing when multi-stream overlap
            # is selected.  The old _maybe_sync_shared_experts_stream helper
            # was removed from MoERunner; the current API explicitly returns
            # whether the shared experts were launched asynchronously and
            # requires a wait before consuming the output.
            shared_experts_overlapping = self.shared_experts.maybe_forward_async(
                shared_experts_input
            )
            if self.gate is not None:
                router_logits, _ = self.gate(hidden_states)

            with self._sequence_parallel_context():
                hidden_states, router_logits = self._maybe_dispatch(
                    hidden_states,
                    router_logits,
                )
                if not shared_experts_overlapping:
                    self._maybe_apply_shared_experts(
                        shared_experts_input,
                        SharedExpertsOrder.NO_OVERLAP,
                    )
                workspace, output = _qwen35_grouped_workspace(hidden_states)
                mxfp6.qwen35_grouped_gemm_out(
                    workspace,
                    hidden_states,
                    router_logits,
                    state.w1[:256],
                    state.w1_scales[:256],
                    state.w2[:256],
                    state.w2_scales[:256],
                    renormalize=True,
                )
                if shared_experts_overlapping:
                    self.shared_experts.wait()
                shared_output = self.shared_experts.output
                mxfp6.qwen35_grouped_reduce_out(
                    workspace,
                    output,
                    shared_output,
                )
                # The workspace manager owns ``output`` and may reuse it on
                # the next layer/request.  Return an owned tensor so the
                # caller cannot observe scratch-buffer reuse.  In particular,
                # do not replace this with a third workspace view: that view
                # is still temporary and causes corruption at grouped BS.
                return output.clone()
        result = super()._forward_impl(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
        )
        if state is None:
            return result
        shared_output, fused_output = result
        return shared_output + fused_output


def _append_shared_parameter(
    routed_module: torch.nn.Module,
    routed_name: str,
    shared_module: torch.nn.Module,
    shared_name: str,
) -> torch.Tensor:
    routed = getattr(routed_module, routed_name)
    shared = getattr(shared_module, shared_name)
    combined = torch.cat((routed.data, shared.data.unsqueeze(0)), dim=0)
    replace_parameter(routed_module, routed_name, combined)
    combined_parameter = getattr(routed_module, routed_name)
    replace_parameter(shared_module, shared_name, combined_parameter.data[-1])
    return combined_parameter


def try_enable_qwen35_moe_small_batch(layer: torch.nn.Module) -> bool:
    """Install the Qwen3.5-35B TP2 small-batch schedule when compatible."""
    if not envs.VLLM_MXFP6_SM120_QWEN35_FASTPATH:
        logger.info_once(
            "Disabled Qwen3.5-35B TP2 MXFP6 fused small-batch/grouped "
            "schedule; using the generic native MXFP6 MoE runner"
        )
        return False
    moe = layer.moe_config
    vllm_config = get_current_vllm_config()
    if (
        moe.hidden_dim != 2048
        or moe.intermediate_size_per_partition != 256
        or moe.num_experts != 256
        or moe.num_local_experts != 256
        or moe.experts_per_token != 8
        or moe.tp_size != 2
        or moe.ep_size != 1
        or moe.dp_size != 1
        or moe.pcp_size != 1
        or moe.is_sequence_parallel
        or (
            moe.skip_final_all_reduce
            and not getattr(layer, "_mach_fused_ar_norm", False)
        )
        or moe.in_dtype != torch.bfloat16
        or layer.expert_map is not None
        or not layer.renormalize
        or layer.scoring_func != "softmax"
        or layer.custom_routing_function is not None
        or layer.routed_scaling_factor != 1.0
        or layer.apply_router_weight_on_input
        or moe.activation != MoEActivation.SILU
        or moe.has_bias
        or moe.swiglu_limit is not None
        or not isinstance(vllm_config.additional_config, dict)
    ):
        return False

    runner = vllm_config.compilation_config.static_forward_context.get(layer.layer_name)
    if (
        not isinstance(runner, Mxfp6Sm120MoERunner)
        or runner.gate is None
        or runner.shared_experts is None
        or runner.enable_dbo
    ):
        return False
    shared_layer = runner.shared_experts._layer
    if (
        not hasattr(shared_layer, "gate_up_proj")
        or not hasattr(shared_layer, "down_proj")
        or shared_layer.expert_gate is None
    ):
        return False

    expected_shapes = (
        (layer.w13_weight, (256, 512, 1536)),
        (shared_layer.gate_up_proj.weight, (512, 1536)),
        (layer.w2_weight, (256, 2048, 192)),
        (shared_layer.down_proj.weight, (2048, 192)),
        (layer.w13_weight_scale, (256, 512 * 64)),
        (shared_layer.gate_up_proj.weight_scale, (512 * 64,)),
        (layer.w2_weight_scale, (256, 2048 * 8)),
        (shared_layer.down_proj.weight_scale, (2048 * 8,)),
        (runner.gate.weight, (256, 2048)),
        (shared_layer.expert_gate.weight, (1, 2048)),
    )
    if any(tuple(tensor.shape) != shape for tensor, shape in expected_shapes):
        logger.debug(
            "Skipping Qwen3.5 MXFP6 small-batch specialization for %s due "
            "to weight shapes",
            layer.layer_name,
        )
        return False

    w1 = _append_shared_parameter(
        layer,
        "w13_weight",
        shared_layer.gate_up_proj,
        "weight",
    )
    w2 = _append_shared_parameter(
        layer,
        "w2_weight",
        shared_layer.down_proj,
        "weight",
    )
    w1_scales = _append_shared_parameter(
        layer,
        "w13_weight_scale",
        shared_layer.gate_up_proj,
        "weight_scale",
    )
    w2_scales = _append_shared_parameter(
        layer,
        "w2_weight_scale",
        shared_layer.down_proj,
        "weight_scale",
    )
    combined_gate = torch.cat(
        (runner.gate.weight.data, shared_layer.expert_gate.weight.data),
        dim=0,
    )

    device = layer.w13_weight.device
    workspaces: dict[int, _Qwen35MoeSmallBatchWorkspace] = {}
    for tokens in (1, 2, 4, 8):
        routes = tokens * 9
        workspaces[tokens] = _Qwen35MoeSmallBatchWorkspace(
            padded_hidden_states=torch.zeros(
                (tokens, 2048), device=device, dtype=torch.bfloat16
            ),
            quantized=torch.empty((tokens, 2048), device=device, dtype=torch.uint8),
            input_scales=torch.empty((tokens, 64), device=device, dtype=torch.uint8),
            routed_logits=torch.empty(
                (tokens, 256), device=device, dtype=torch.bfloat16
            ),
            topk_weights=torch.empty((tokens, 8), device=device, dtype=torch.float32),
            topk_ids=torch.empty((tokens, 8), device=device, dtype=torch.int32),
            shared_gate=torch.empty((tokens,), device=device, dtype=torch.bfloat16),
            w1_partial=torch.empty(
                (576 if tokens in (4, 8) else 288, 64),
                device=device,
                dtype=torch.float32,
            ),
            activation=torch.empty((routes, 256), device=device, dtype=torch.uint8),
            activation_scales=torch.empty(
                (routes, 8), device=device, dtype=torch.uint8
            ),
            w2_partial=(
                torch.empty((256, 9, 16), device=device, dtype=torch.float32)
                if tokens == 1
                else None
            ),
            output=torch.empty((tokens, 2048), device=device, dtype=torch.bfloat16),
        )
    runner._mxfp6_sm120_qwen35_small_batch_state = _Qwen35MoeSmallBatchState(
        combined_gate=combined_gate,
        w1=w1,
        w1_scales=w1_scales,
        w2=w2,
        w2_scales=w2_scales,
        workspaces=workspaces,
    )
    # Reuse vLLM's canonical MoE custom op.  The fast implementation is
    # selected by the runner stored in static_forward_context; using a second
    # op name here makes Inductor treat the call as a different opaque graph
    # boundary and can invalidate the alias/dependency assumptions made by the
    # MoE compiler path.
    runner._forward_entry = torch.ops.vllm.moe_forward
    # This post-load op selection is not part of Dynamo's traced-file cache key.
    _prepare_qwen35_moe_graph_cache(vllm_config)
    logger.info_once(
        "Enabled Qwen3.5-35B TP2 MXFP6 fused small-batch router/shared-expert schedule"
    )
    return True


class Mxfp6Sm120Experts(mk.FusedMoEExpertsModular):
    """SM120 grouped MMA with MXFP8 activations and packed MXFP6 weights."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(
            moe_config,
            quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        if quant_config.w1_scale is None or quant_config.w2_scale is None:
            raise ValueError("MXFP6 SM120 MoE requires packed weight scales")
        if quant_config.w1_bias is not None or quant_config.w2_bias is not None:
            raise ValueError("MXFP6 SM120 MoE does not support expert bias")
        if quant_config.gemm1_clamp_limit is not None:
            raise ValueError("MXFP6 SM120 MoE does not support SwiGLU clamping")

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return is_mxfp6_sm120_moe_available()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp6E3M2Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return not moe_parallel_config.use_batched_activation_format

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim % 128 == 0

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        del expert_tokens_meta
        if (
            20 <= M <= 96
            and N == 512
            and K == 2048
            and topk == 8
            and global_num_experts == local_num_experts == 256
            and activation == MoEActivation.SILU
        ):
            mxfp6 = _import_mxfp6()
            if _has_qwen35_grouped_moe(mxfp6):
                workspace13, workspace2 = mxfp6.qwen35_grouped_workspace_shapes(M)
                return workspace13, workspace2, (M, K)
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace13 = (M * topk, max(N, K))
        workspace2 = (M * topk, max(activation_out_dim, K))
        output = (M, K)
        return workspace13, workspace2, output

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        del a1q_scale, a2_scale
        if apply_router_weight_on_input:
            raise ValueError("MXFP6 SM120 MoE requires router weights on output")
        if expert_tokens_meta is not None:
            raise ValueError("MXFP6 SM120 MoE requires standard routed activations")
        if activation != MoEActivation.SILU:
            raise ValueError("MXFP6 SM120 MoE currently supports only SiLU")

        hidden_states = hidden_states.contiguous()
        topk_ids = topk_ids.contiguous()
        topk_weights = topk_weights.to(torch.float32).contiguous()
        tokens, hidden_size = hidden_states.shape
        topk = topk_ids.shape[1]
        w1_scale = self.w1_scale
        w2_scale = self.w2_scale
        assert w1_scale is not None and w2_scale is not None
        if (
            expert_map is None
            and w1.shape[0] == global_num_experts + 1
            and w2.shape[0] == global_num_experts + 1
        ):
            w1 = w1[:global_num_experts]
            w2 = w2[:global_num_experts]
            w1_scale = w1_scale[:global_num_experts]
            w2_scale = w2_scale[:global_num_experts]
        local_experts = w1.shape[0]
        routed_rows = tokens * topk
        if w1.shape[2] * 4 != hidden_size * 3:
            raise ValueError("w1 packed K does not match the activation")
        intermediate_size = w2.shape[2] * 4 // 3
        if w1.shape[1] != 2 * intermediate_size or w2.shape[1] != hidden_size:
            raise ValueError("MXFP6 MoE weight shapes are inconsistent")

        mxfp6 = _import_mxfp6()
        if (
            20 <= tokens <= 96
            and hidden_states.dtype == torch.bfloat16
            and hidden_size == 2048
            and topk == 8
            and global_num_experts == local_experts == 256
            and intermediate_size == 256
            and expert_map is None
            and topk_ids.dtype == torch.int32
            and tuple(w1.shape) == (256, 512, 1536)
            and tuple(w2.shape) == (256, 2048, 192)
            and _has_qwen35_grouped_moe(mxfp6)
        ):
            torch.ops.vllm.mxfp6_sm120_qwen35_grouped_moe(
                output,
                hidden_states,
                w1,
                w1_scale,
                w2,
                w2_scale,
                topk_weights,
                topk_ids,
                workspace13,
                workspace2,
            )
            return

        quantized, logical_scales = mxfp6_sm120_quantize_mxfp8(hidden_states)
        permuted_values = _resize_cache(
            workspace2.view(torch.float8_e4m3fn),
            (routed_rows, hidden_size),
        )
        if expert_map is None and global_num_experts != local_experts:
            raise ValueError("global and local expert counts require an expert_map")
        (
            packed_scales,
            expert_offsets,
            scale_offsets,
            inverse_permutation,
        ) = mxfp6_sm120_route(
            permuted_values,
            quantized,
            logical_scales,
            topk_ids,
            expert_map,
            local_experts,
        )

        gemm1_output = _resize_cache(
            workspace13,
            (routed_rows, w1.shape[1]),
        )
        mxfp6_sm120_grouped_gemm(
            gemm1_output,
            permuted_values,
            packed_scales,
            w1,
            w1_scale,
            expert_offsets,
            scale_offsets,
        )

        gemm2_output = _resize_cache(
            workspace2,
            (routed_rows, hidden_size),
        )
        mxfp6_sm120_silu_grouped_gemm(
            gemm2_output,
            gemm1_output,
            w2,
            w2_scale,
            expert_offsets,
            scale_offsets,
        )
        mxfp6_sm120_reduce(
            output,
            gemm2_output,
            topk_weights,
            inverse_permutation,
        )


def make_mxfp6_sm120_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> mk.FusedMoEKernel:
    """Construct the standard prepare/experts/finalize SM120 MoE chain."""
    prepare_finalize = maybe_make_prepare_finalize(
        moe_config,
        moe_quant_config,
        routing_tables,
        allow_new_interface=True,
    )
    if (
        prepare_finalize is None
        or prepare_finalize.activation_format != mk.FusedMoEActivationFormat.Standard
    ):
        raise ValueError("MXFP6 SM120 MoE requires the standard activation format")
    experts = Mxfp6Sm120Experts(moe_config, moe_quant_config)
    return mk.FusedMoEKernel(prepare_finalize, experts)
