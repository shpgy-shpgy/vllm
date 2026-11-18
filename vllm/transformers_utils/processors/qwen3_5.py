# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy
from functools import lru_cache

import torch
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


class Qwen3_5Bf16ImageProcessor(Qwen2VLImageProcessor):
    def patchify(
        self,
        images: torch.Tensor,
        patch_size: int,
        merge_size: int,
        temporal_patch_size: int,
    ) -> tuple[torch.Tensor, int, int]:
        # The model consumes BF16 patches; cast before reordering and duplication.
        if images.is_floating_point():
            images = images.to(torch.bfloat16)
        return super().patchify(images, patch_size, merge_size, temporal_patch_size)


@lru_cache(maxsize=32)
def get_bf16_image_processor(processor: Qwen3VLProcessor) -> Qwen3VLProcessor:
    image_processor = processor.image_processor
    if type(image_processor) is not Qwen2VLImageProcessor or not hasattr(
        image_processor, "patchify"
    ):
        return processor
    processor = copy(processor)
    processor.image_processor = Qwen3_5Bf16ImageProcessor(**image_processor.to_dict())
    return processor
