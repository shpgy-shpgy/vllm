# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_qwen35_patchify_converts_before_reordering(dtype):
    from vllm.transformers_utils.processors.qwen3_5 import Qwen3_5Bf16ImageProcessor

    images = torch.arange(3 * 56 * 56).reshape(1, 3, 56, 56).to(dtype)
    expected_images = images.bfloat16() if images.is_floating_point() else images
    original = Qwen2VLImageProcessor()
    optimized = Qwen3_5Bf16ImageProcessor()
    expected, expected_h, expected_w = original.patchify(expected_images, 14, 2, 2)
    actual, actual_h, actual_w = optimized.patchify(images, 14, 2, 2)
    assert (actual_h, actual_w) == (expected_h, expected_w)
    assert actual.dtype == expected_images.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
