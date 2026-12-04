# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission and instance-local SM120 adapters for Qwen3.5-0.8B MXFP8."""

import importlib.util
import types

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)
NATIVE_BACKEND = "qwen35-08b-native"
LLM_SHAPES = {(7168, 1024), (8192, 1024), (5120, 1024), (1024, 3584), (1024, 2048)}


def configure(config):
    """Share the admission decision with API processors and engine workers."""
    from vllm.mach.mxfp6.auto_defaults import model_size

    mc = config.model_config
    if mc is None:
        return
    offload = getattr(config, "offload_config", None)
    mc.mach_qwen35_08b = False
    mc.mach_qwen35_08b = (
        envs.VLLM_MXFP6_SM120_MXFP8_NATIVE
        and model_size(config) == "0.8b"
        and not getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0)
        and not getattr(getattr(offload, "prefetch", None), "offload_group_size", 0)
        and not getattr(
            getattr(config, "compilation_config", None), "compile_mm_encoder", False
        )
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
        and importlib.util.find_spec("mxfp6") is not None
    )


def image_processor(model_config):
    """Return the shared normalization reference for the image-only profile."""
    mm = model_config.multimodal_config
    if (
        not getattr(model_config, "mach_qwen35_08b", False)
        or mm is None
        or mm.language_model_only
        or mm.get_limit_per_prompt("video") != 0
    ):
        return None
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )

    from vllm.transformers_utils.processor import cached_processor_from_config

    processor = cached_processor_from_config(model_config).image_processor
    if (
        type(processor) is Qwen2VLImageProcessor
        and hasattr(processor, "patchify")
        and len(processor.image_mean) == len(processor.image_std) == 3
    ):
        return processor
    return None


def _project(layer, x, bias=True):
    import flashinfer

    if isinstance(x, tuple):
        a, sa, shape = x
    else:
        shape = x.shape
        a, sa = flashinfer.mxfp8_quantize(
            x.reshape(-1, shape[-1]).contiguous(), is_sf_swizzled_layout=True
        )
    y = torch.ops.mxfp8_sm120.gemm(
        a, layer._vision_w, sa, layer._vision_sf, None, None, -1, 1, 1, 0, False
    )
    if bias and layer.bias is not None:
        y = y + layer.bias
    return y.reshape(*shape[:-1], layer._vision_w.shape[0])


def _linear(self, x):
    y = _project(self, x)
    return (y, None) if self.return_bias else y


def _mlp(self, x):
    from vllm.mach.mxfp6.qwen35_08b_kernels import bias_gelu_quant

    y = _project(self.linear_fc1, x, bias=False)
    return _project(
        self.linear_fc2, bias_gelu_quant(y, self.linear_fc1.bias, tanh=True)
    )


def _merger(self, x):
    from vllm.mach.mxfp6.qwen35_08b_kernels import bias_gelu_quant

    if self.use_postshuffle_norm:
        x = self.norm(x.view(-1, self.hidden_size))
    else:
        x = self.norm(x).view(-1, self.hidden_size)
    y = _project(self.linear_fc1, x, bias=False)
    return _project(
        self.linear_fc2, bias_gelu_quant(y, self.linear_fc1.bias, tanh=False)
    )


def _attention_raw(
    attn,
    x,
    cu_seqlens,
    rotary_pos_emb_cos,
    rotary_pos_emb_sin,
    max_seqlen,
    sequence_lengths,
    *,
    proj_bias=True,
):
    from vllm.mach.mxfp6.qwen35_08b_kernels import qkv_bias_rope_

    qkv = _project(attn.qkv, x, bias=False)
    seq, batch, _ = qkv.shape
    assert batch == 1
    num_heads = attn.num_attention_heads_per_partition
    head_dim = attn.hidden_size_per_attention_head
    qkv_bias_rope_(
        qkv.view(seq, -1),
        attn.qkv.bias,
        rotary_pos_emb_cos,
        rotary_pos_emb_sin,
        num_heads,
        head_dim,
    )
    q, k, v = qkv.view(1, seq, 3, num_heads, head_dim).unbind(dim=2)
    context = attn.attn(
        query=q,
        key=k,
        value=v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        sequence_lengths=sequence_lengths,
    )
    return _project(attn.proj, context.reshape(seq, 1, -1), bias=proj_bias)


def _attention(
    self,
    x,
    cu_seqlens,
    rotary_pos_emb_cos,
    rotary_pos_emb_sin,
    max_seqlen,
    sequence_lengths,
):
    return _attention_raw(
        self,
        x,
        cu_seqlens,
        rotary_pos_emb_cos,
        rotary_pos_emb_sin,
        max_seqlen,
        sequence_lengths,
        proj_bias=True,
    )


def _mlp_raw(mlp, x):
    from vllm.mach.mxfp6.qwen35_08b_kernels import bias_gelu_quant

    y = _project(mlp.linear_fc1, x, bias=False)
    return _project(
        mlp.linear_fc2, bias_gelu_quant(y, mlp.linear_fc1.bias, tanh=True), bias=False
    )


def _vision_forward(
    self,
    x: torch.Tensor,
    grid_thw: torch.Tensor | list[list[int]],
    *,
    encoder_metadata: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    from vllm.mach.mxfp6.qwen35_08b_kernels import (
        bias_gelu_quant,
        normalize_pixels,
        residual_bias_layer_norm_merge_quant,
        residual_bias_layer_norm_quant,
    )

    if x.dtype == torch.uint8 and hasattr(self, "_pixel_normalization_lut"):
        hidden_states = normalize_pixels(
            x.to(device=self.device, non_blocking=True),
            self._pixel_normalization_lut,
        )
    else:
        hidden_states = self.input_norm(
            x.to(device=self.device, non_blocking=True), self.dtype
        )
    hidden_states = self.patch_embed(hidden_states)

    if encoder_metadata is None:
        grid_thw_list = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
        encoder_metadata = self.prepare_encoder_metadata(grid_thw_list)

    cu_seqlens = encoder_metadata["cu_seqlens"]
    cos = encoder_metadata["rotary_pos_emb_cos"]
    sin = encoder_metadata["rotary_pos_emb_sin"]
    max_seqlen = encoder_metadata["max_seqlen"]
    sequence_lengths = encoder_metadata.get("sequence_lengths")

    hidden_states = hidden_states.unsqueeze(1)
    pos_embeds = encoder_metadata["pos_embeds"].unsqueeze(1)
    blocks = self.blocks
    num_blocks = len(blocks)

    x_q = residual_bias_layer_norm_quant(
        hidden_states,
        pos_embeds,
        None,
        blocks[0].norm1.weight,
        blocks[0].norm1.bias,
        blocks[0].norm1.eps,
    )

    for idx, blk in enumerate(blocks):
        attn_raw = _attention_raw(
            blk.attn,
            x_q,
            cu_seqlens,
            cos,
            sin,
            max_seqlen,
            sequence_lengths,
            proj_bias=False,
        )
        mlp_in_q = residual_bias_layer_norm_quant(
            hidden_states,
            attn_raw,
            blk.attn.proj.bias,
            blk.norm2.weight,
            blk.norm2.bias,
            blk.norm2.eps,
        )
        mlp_raw = _mlp_raw(blk.mlp, mlp_in_q)
        if idx + 1 < num_blocks:
            next_norm = blocks[idx + 1].norm1
            x_q = residual_bias_layer_norm_quant(
                hidden_states,
                mlp_raw,
                blk.mlp.linear_fc2.bias,
                next_norm.weight,
                next_norm.bias,
                next_norm.eps,
            )
        else:
            merger_in_q = residual_bias_layer_norm_merge_quant(
                hidden_states,
                mlp_raw,
                blk.mlp.linear_fc2.bias,
                self.merger.norm.weight,
                self.merger.norm.bias,
                self.merger.norm.eps,
            )

    y = _project(self.merger.linear_fc1, merger_in_q, bias=False)
    return _project(
        self.merger.linear_fc2,
        bias_gelu_quant(y, self.merger.linear_fc1.bias, tanh=False),
    )


@torch.inference_mode()
def prepare_vision(model, config):
    """Keep raw checkpoint weights alive before generic scale postprocessing."""
    if not getattr(config.model_config, "mach_qwen35_08b", False):
        return
    hf = config.model_config.hf_config.vision_config
    if (
        (hf.hidden_size, hf.intermediate_size, hf.depth, hf.num_heads)
        != (768, 3072, 12, 12)
        or hf.hidden_act != "gelu_pytorch_tanh"
        or model.deepstack_visual_indexes
    ):
        return
    from vllm.model_executor.kernels.linear.mxfp8 import mxfp6_sm120 as native
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        swizzle_mxfp8_scale,
    )
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    linears: list[torch.nn.Module] = []
    for block in model.blocks:
        linears.extend(
            (
                block.attn.qkv,
                block.attn.proj,
                block.mlp.linear_fc1,
                block.mlp.linear_fc2,
            )
        )
    linears.extend((model.merger.linear_fc1, model.merger.linear_fc2))
    # BF16 encoders keep their original math; this adapter consumes joint exports.
    if any(
        layer.weight.dtype != torch.float8_e4m3fn
        or not hasattr(layer, "weight_scale")
        or layer.weight_scale.dtype != torch.uint8
        or layer.skip_bias_add
        for layer in linears
    ):
        return
    native.load_mxfp6_sm120_mxfp8_libraries()
    for layer in linears:
        w = layer.weight.data.contiguous()
        n, k = w.shape
        assert tuple(layer.weight_scale.shape) == (n, k // 32)
        layer._vision_w = w
        layer._vision_sf = swizzle_mxfp8_scale(
            layer.weight_scale.data.contiguous(), M=n, K=k
        )
        layer.forward = types.MethodType(_linear, layer)
    for block in model.blocks:
        block.mlp.forward = types.MethodType(_mlp, block.mlp)
        if (
            model.attn_backend == AttentionBackendEnum.FLASH_ATTN
            and block.attn.qkv.bias is not None
        ):
            block.attn.forward = types.MethodType(_attention, block.attn)
    model.merger.forward = types.MethodType(_merger, model.merger)
    can_fuse_forward = (
        model.attn_backend == AttentionBackendEnum.FLASH_ATTN
        and model.spatial_merge_size == 2
        and not model.merger.use_postshuffle_norm
        and all(layer.bias is not None for layer in linears)
        and isinstance(model.merger.norm, torch.nn.LayerNorm)
        and all(
            isinstance(block.norm1, torch.nn.LayerNorm)
            and isinstance(block.norm2, torch.nn.LayerNorm)
            for block in model.blocks
        )
    )
    if can_fuse_forward:
        model.forward = types.MethodType(_vision_forward, model)
        logger.info(
            "Qwen3.5-0.8B: 50 native vision linears, fused QKV bias+RoPE, "
            "residual+bias+LayerNorm+quant and GELU+quant"
        )
    else:
        logger.info(
            "Qwen3.5-0.8B: 50 native vision linears, GELU/quant and QK RoPE fusion"
        )


def prepare_normalization(model, config):
    mm = getattr(config.model_config, "multimodal_config", None)
    if mm is not None and mm.mm_device_do_normalize is False:
        return
    processor = image_processor(config.model_config)
    if processor is None:
        return
    from vllm.transformers_utils.processors.qwen3_5 import normalization_lut

    model.register_buffer(
        "_pixel_normalization_lut",
        normalization_lut(processor).to(model.device),
        persistent=False,
    )


_LLM_OPS_REGISTERED = False


def _is_eligible_mxfp8_linear(linear, expected_shape: tuple[int, int]) -> bool:
    from .native import _kernel as linear_kernel
    from .swiglu_quant import _is_mach_sm120_mxfp8_kernel

    kernel = linear_kernel(linear)
    return (
        getattr(linear, "tp_size", None) == 1
        and getattr(linear, "bias", None) is None
        and hasattr(linear, "weight")
        and hasattr(linear, "weight_scale")
        and tuple(linear.weight.shape) == expected_shape
        and _is_mach_sm120_mxfp8_kernel(kernel)
        and linear.weight.dtype == torch.float8_e4m3fn
        and linear.weight_scale.dtype == torch.uint8
        and linear.weight.is_cuda
        and linear.weight.is_contiguous()
        and linear.weight_scale.device == linear.weight.device
        and linear.weight_scale.is_contiguous()
    )


def _gdn_norm_quant_out_impl(
    core: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    from vllm_mach.mxfp6.dense_mxfp8 import _packed_gemm

    from vllm.mach.mxfp6.qwen35_08b_kernels import gdn_gated_rms_norm_quant

    if core.shape[0] == 0:
        return core.new_empty((0, weight.shape[0]))
    q, sf = gdn_gated_rms_norm_quant(core, z, norm_weight, eps)
    return _packed_gemm(q, weight, sf, weight_scale)


def _gdn_norm_quant_out_fake(
    core: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    return core.new_empty((core.shape[0], weight.shape[0]))


def _add_norm_quant_proj_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_mach.mxfp6.dense_mxfp8 import _packed_gemm

    from vllm.mach.mxfp6.qwen35_08b_kernels import add_gemma_rmsnorm_quant

    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0])), torch.empty_like(residual)
    q, sf, residual_out = add_gemma_rmsnorm_quant(x, residual, gamma, eps)
    return _packed_gemm(q, weight, sf, weight_scale), residual_out


def _add_norm_quant_proj_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty((x.shape[0], weight.shape[0])), torch.empty_like(residual)


def _sigmoid_gate_quant_out_impl(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    from vllm_mach.mxfp6.dense_mxfp8 import _packed_gemm

    from vllm.mach.mxfp6.qwen35_08b_kernels import sigmoid_gate_quant

    if attn_output.shape[0] == 0:
        return attn_output.new_empty((0, weight.shape[0]))
    q, sf = sigmoid_gate_quant(attn_output, gate)
    return _packed_gemm(q, weight, sf, weight_scale)


def _sigmoid_gate_quant_out_fake(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    return attn_output.new_empty((attn_output.shape[0], weight.shape[0]))


def _register_llm_ops() -> None:
    global _LLM_OPS_REGISTERED
    if _LLM_OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="mach_qwen35_08b_gdn_norm_quant_out",
        op_func=_gdn_norm_quant_out_impl,
        mutates_args=[],
        fake_impl=_gdn_norm_quant_out_fake,
    )
    direct_register_custom_op(
        op_name="mach_qwen35_08b_add_norm_quant_proj",
        op_func=_add_norm_quant_proj_impl,
        mutates_args=[],
        fake_impl=_add_norm_quant_proj_fake,
    )
    direct_register_custom_op(
        op_name="mach_qwen35_08b_sigmoid_gate_quant_out",
        op_func=_sigmoid_gate_quant_out_impl,
        mutates_args=[],
        fake_impl=_sigmoid_gate_quant_out_fake,
    )
    _LLM_OPS_REGISTERED = True


def prepare_llm(model, config) -> int:
    """Fuse Qwen3.5-0.8B LLM norms/gates with MXFP8 quantization on SM120."""
    mc = config.model_config
    if (
        mc is None
        or not getattr(mc, "mach_qwen35_08b", False)
        or config.lora_config is not None
        or config.speculative_config is not None
        or config.parallel_config.tensor_parallel_size != 1
        or mc.dtype != torch.bfloat16
    ):
        return 0
    hf = mc.hf_text_config
    if (
        getattr(hf, "model_type", None) != "qwen3_5_text"
        or getattr(hf, "hidden_size", None) != 1024
        or getattr(hf, "intermediate_size", None) != 3584
    ):
        return 0

    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    _register_llm_ops()
    gdn_count = 0
    attn_count = 0
    layer_count = 0

    for mod in model.modules():
        if (
            type(mod) is QwenGatedDeltaNetAttention
            and not getattr(mod, "_mach_08b_gdn_out", False)
            and mod.tp_size == 1
            and mod.num_v_heads == 16
            and mod.head_v_dim == 128
            and mod.norm.bias is None
            and mod.norm.norm_before_gate
            and mod.norm.activation in ("silu", "swish")
            and tuple(mod.norm.weight.shape) == (128,)
            and _is_eligible_mxfp8_linear(mod.out_proj, (1024, 2048))
        ):
            orig_out = mod._output_projection

            def _gdn_out_proj(
                this,
                core_attn_out: torch.Tensor,
                z: torch.Tensor,
                _orig=orig_out,
            ) -> torch.Tensor:
                if (
                    core_attn_out.ndim != 3
                    or z.ndim != 3
                    or core_attn_out.dtype != torch.bfloat16
                    or z.dtype != torch.bfloat16
                    or not core_attn_out.is_cuda
                ):
                    return _orig(core_attn_out, z)
                return torch.ops.vllm.mach_qwen35_08b_gdn_norm_quant_out(
                    core_attn_out,
                    z,
                    this.norm.weight,
                    this.norm.eps,
                    this.out_proj.weight,
                    this.out_proj.weight_scale,
                )

            mod._output_projection = types.MethodType(  # type: ignore[method-assign]
                _gdn_out_proj, mod
            )
            mod._mach_08b_gdn_out = True
            gdn_count += 1

        elif (
            type(mod) is Qwen3NextAttention
            and not getattr(mod, "_mach_08b_attn", False)
            and mod.attn_output_gate
            and _is_eligible_mxfp8_linear(mod.o_proj, (1024, 2048))
        ):

            def _forward_from_qkv(
                this, qkv: torch.Tensor, positions: torch.Tensor
            ) -> torch.Tensor:
                q, k, v, gate = this._project_qkv_gate(qkv, positions)
                attn_output = this.attn(q, k, v)
                if (
                    gate is not None
                    and attn_output.ndim == 2
                    and gate.ndim == 2
                    and attn_output.shape == gate.shape
                    and attn_output.dtype == torch.bfloat16
                    and gate.dtype == torch.bfloat16
                    and attn_output.is_cuda
                ):
                    return torch.ops.vllm.mach_qwen35_08b_sigmoid_gate_quant_out(
                        attn_output,
                        gate,
                        this.o_proj.weight,
                        this.o_proj.weight_scale,
                    )
                if gate is not None:
                    attn_output = attn_output * torch.sigmoid(gate)
                output, _ = this.o_proj(attn_output)
                return output

            def _attn_forward(
                this, positions: torch.Tensor, hidden_states: torch.Tensor
            ) -> torch.Tensor:
                qkv, _ = this.qkv_proj(hidden_states)
                return this._mach_08b_forward_from_qkv(qkv, positions)

            mod._mach_08b_forward_from_qkv = types.MethodType(_forward_from_qkv, mod)
            mod.forward = types.MethodType(  # type: ignore[method-assign]
                _attn_forward, mod
            )
            mod._mach_08b_attn = True
            attn_count += 1

    for layer in model.modules():
        if (
            type(layer) is not Qwen3_5DecoderLayer
            or getattr(layer, "_mach_norm_quant", False)
            or getattr(layer, "_mach_08b_layer", False)
            or layer.layer_scale
            or layer.use_attn_reduce_scatter_for_moe
            or layer.use_fused_ar_gemma_norm
            or not getattr(layer.mlp, "_mach_swiglu_quant", False)
            or type(layer.post_attention_layernorm) is not GemmaRMSNorm
            or not _is_eligible_mxfp8_linear(layer.mlp.gate_up_proj, (7168, 1024))
            or not _is_eligible_mxfp8_linear(layer.mlp.down_proj, (1024, 3584))
        ):
            continue
        layer.post_attention_layernorm._mach_gamma = (
            layer.post_attention_layernorm.weight.detach().float().add(1).contiguous()
        )
        fuse_input_qkv = (
            layer.layer_type == "full_attention"
            and type(layer.input_layernorm) is GemmaRMSNorm
            and getattr(layer.self_attn, "_mach_08b_attn", False)
            and _is_eligible_mxfp8_linear(layer.self_attn.qkv_proj, (5120, 1024))
        )
        if fuse_input_qkv:
            layer.input_layernorm._mach_gamma = (
                layer.input_layernorm.weight.detach().float().add(1).contiguous()
            )
        original = layer.forward

        def _layer_forward(
            this,
            hidden_states,
            residual,
            positions=None,
            _original=original,
            _fuse_input_qkv=fuse_input_qkv,
            **kwargs,
        ):
            if (
                hidden_states.ndim != 2
                or hidden_states.dtype != torch.bfloat16
                or not hidden_states.is_cuda
            ):
                return _original(hidden_states, residual, positions, **kwargs)
            if _fuse_input_qkv and residual is not None:
                in_norm = this.input_layernorm
                qkv_proj = this.self_attn.qkv_proj
                qkv, residual = torch.ops.vllm.mach_qwen35_08b_add_norm_quant_proj(
                    hidden_states,
                    residual,
                    in_norm._mach_gamma,
                    in_norm.variance_epsilon,
                    qkv_proj.weight,
                    qkv_proj.weight_scale,
                )
                hidden_states = this.self_attn._mach_08b_forward_from_qkv(
                    qkv, positions
                )
            else:
                if residual is None:
                    residual = hidden_states
                    hidden_states = this.input_layernorm(hidden_states)
                else:
                    hidden_states, residual = this.input_layernorm(
                        hidden_states, residual
                    )
                if this.layer_type == "linear_attention":
                    hidden_states = this.linear_attn(hidden_states=hidden_states)
                else:
                    hidden_states = this.self_attn(
                        hidden_states=hidden_states, positions=positions
                    )
            post_norm = this.post_attention_layernorm
            up, down = this.mlp.gate_up_proj, this.mlp.down_proj
            gate_up, residual = torch.ops.vllm.mach_qwen35_08b_add_norm_quant_proj(
                hidden_states,
                residual,
                post_norm._mach_gamma,
                post_norm.variance_epsilon,
                up.weight,
                up.weight_scale,
            )
            hidden_states = torch.ops.vllm.mach_mxfp8_swiglu_down(
                gate_up,
                down.weight,
                down.weight_scale,
                "mach-sm120-native",
                False,
            )
            return hidden_states, residual

        layer.forward = types.MethodType(  # type: ignore[method-assign]
            _layer_forward, layer
        )
        layer._mach_08b_layer = True
        layer_count += 1

    if gdn_count or attn_count or layer_count:
        logger.info(
            "Qwen3.5-0.8B LLM fusion: %d GDN norm+quant, %d FullAttn gate+quant, "
            "%d decoder add+norm+quant layers",
            gdn_count,
            attn_count,
            layer_count,
        )
    return gdn_count + attn_count + layer_count
