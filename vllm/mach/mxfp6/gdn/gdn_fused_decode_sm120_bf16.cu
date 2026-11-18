// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// BF16 recurrent-state specialization of the validated SM120 GDN kernel.
// Include dependencies before substituting the state-storage types used by the
// FP16 specialization. This leaves the original FP16/FP32 source and its
// packaged binary digest unchanged.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <atomic>
#include "tvm_ffi_utils.h"

#define __half __nv_bfloat16
#define __half2 __nv_bfloat162
#define __half22float2 __bfloat1622float2
#define __floats2half2_rn __floats2bfloat162_rn
#define dl_float16 dl_bfloat16
#include "gdn_fused_decode_sm120.cu"
#undef dl_float16
#undef __floats2half2_rn
#undef __half22float2
#undef __half2
#undef __half
