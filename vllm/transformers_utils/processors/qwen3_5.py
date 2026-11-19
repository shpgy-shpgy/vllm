# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy
from functools import lru_cache

import torch
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


def normalization_signature(processor):
    return (
        processor.do_rescale,
        processor.rescale_factor,
        processor.do_normalize,
        tuple(processor.image_mean),
        tuple(processor.image_std),
    )


def normalization_lut(processor):
    values = torch.arange(256, dtype=torch.uint8).view(1, 1, 1, 256)
    values = processor.rescale_and_normalize(
        values.expand(1, 3, 1, 256), *normalization_signature(processor)
    )
    return values.reshape(3, 256).to(torch.bfloat16).contiguous()


class Qwen3_5DeviceImageProcessor(Qwen2VLImageProcessor):
    def rescale_and_normalize(
        self, images, do_rescale, rescale_factor, do_normalize, image_mean, image_std
    ):
        signature = (
            do_rescale,
            rescale_factor,
            do_normalize,
            tuple(image_mean),
            tuple(image_std),
        )
        if images.dtype == torch.uint8 and signature == self._device_normalization:
            return images
        # Reserve uint8 patches for the device LUT. Request overrides must remain
        # distinguishable even when both CPU normalization steps are disabled.
        return (
            super()
            .rescale_and_normalize(
                images, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            .to(torch.bfloat16)
        )


@lru_cache(maxsize=32)
def get_device_image_processor(processor, signature):
    image_processor = processor.image_processor
    if type(image_processor) is not Qwen2VLImageProcessor or not hasattr(
        image_processor, "patchify"
    ):
        return processor
    processor = copy(processor)
    processor.image_processor = Qwen3_5DeviceImageProcessor(**image_processor.to_dict())
    processor.image_processor._device_normalization = signature
    return processor


class Qwen3_5Bf16ImageProcessor(Qwen2VLImageProcessor):
    def patchify(
        self,
        images: torch.Tensor,
        patch_size: int,
        merge_size: int,
        temporal_patch_size: int,
    ) -> tuple[torch.Tensor, int, int]:
        # Normalize in FP32, then shrink the data before spatial reordering
        # and temporal duplication. vLLM would cast the final patches anyway.
        if images.is_floating_point():
            images = images.to(torch.bfloat16)
        return super().patchify(images, patch_size, merge_size, temporal_patch_size)


@lru_cache(maxsize=32)
def get_bf16_image_processor(processor: Qwen3VLProcessor) -> Qwen3VLProcessor:
    """Copy the HF processor without mutating its globally cached instance."""
    image_processor = processor.image_processor
    if type(image_processor) is not Qwen2VLImageProcessor or not hasattr(
        image_processor, "patchify"
    ):
        return processor

    processor = copy(processor)
    processor.image_processor = Qwen3_5Bf16ImageProcessor(**image_processor.to_dict())
    return processor
