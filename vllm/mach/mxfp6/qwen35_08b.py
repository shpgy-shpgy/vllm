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


def _attention(
    self,
    x,
    cu_seqlens,
    rotary_pos_emb_cos,
    rotary_pos_emb_sin,
    max_seqlen,
    sequence_lengths,
):
    from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb_qkv_

    qkv, _ = self.qkv(x)
    seq, batch, _ = qkv.shape
    assert batch == 1
    qkv = qkv.view(
        1,
        seq,
        3,
        self.num_attention_heads_per_partition,
        self.hidden_size_per_attention_head,
    )
    apply_rotary_emb_qkv_(
        qkv, rotary_pos_emb_cos, rotary_pos_emb_sin, interleaved=False
    )
    q, k, v = qkv.unbind(dim=2)
    context = self.attn(
        query=q,
        key=k,
        value=v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        sequence_lengths=sequence_lengths,
    )
    output, _ = self.proj(context.reshape(seq, 1, -1))
    return output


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
        if model.attn_backend == AttentionBackendEnum.FLASH_ATTN:
            block.attn.forward = types.MethodType(_attention, block.attn)
    model.merger.forward = types.MethodType(_merger, model.merger)
    logger.info("Qwen3.5-0.8B: 50 native vision linears, GELU/quant and QK RoPE fusion")


def prepare_normalization(model, config):
    processor = image_processor(config.model_config)
    if processor is None:
        return
    from vllm.transformers_utils.processors.qwen3_5 import normalization_lut

    model.register_buffer(
        "_pixel_normalization_lut",
        normalization_lut(processor).to(model.device),
        persistent=False,
    )
