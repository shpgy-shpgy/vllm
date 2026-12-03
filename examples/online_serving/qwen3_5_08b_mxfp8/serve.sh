#!/usr/bin/env bash
set -euo pipefail
# Serve Qwen3.5-0.8B MXFP8 (persisted vision + LLM W8A8) on SM120.
# All 0.8B runtime optimizations (GPU uint8 normalization LUT, 50 native vision
# MXFP8 linears, vision bias/GELU/quant and QK RoPE fusion, and LLM SwiGLU
# quantization fusion) activate automatically on v0.34.0_opt.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PATH="${MODEL_PATH:-/data1/deploy/qwen3.5_cls/Qwen3.5-0.8B-query-match-vl-3class-261015-v2-mxfp8-encoder-llm}"
VLLM_ROOT="${VLLM_ROOT:-$(cd -- "$SCRIPT_DIR/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$VLLM_ROOT/.venv/bin/python}"
cd "$VLLM_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export VLLM_MACH_MXFP8_SWIGLU_QUANT="${VLLM_MACH_MXFP8_SWIGLU_QUANT:-1}"
export PYTHONPATH="$VLLM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${ENABLE_BENCHMARK_ENDPOINTS:-0}" == "1" ]]; then
  export VLLM_SERVER_DEV_MODE=1
else
  unset VLLM_SERVER_DEV_MODE
fi
exec "$PYTHON_BIN" \
  -m vllm.entrypoints.cli.main \
  serve \
  "$MODEL_PATH" \
  --host \
  "${HOST_BIND:-127.0.0.1}" \
  --port \
  "${PORT:-8080}" \
  --trust-remote-code \
  --tensor-parallel-size \
  1 \
  --max-model-len \
  32768 \
  --served-model-name \
  qwen3.5-fp8 \
  --max-num-seqs \
  84 \
  --gpu-memory-utilization \
  0.8 \
  --attention-backend \
  FLASHINFER \
  --mamba-ssm-cache-dtype \
  bfloat16 \
  --reasoning-parser \
  qwen3 \
  --chat-template-content-format \
  openai \
  --api-server-count \
  "${API_SERVER_COUNT:-4}" \
  --no-enable-log-requests \
  --disable-uvicorn-access-log \
  --renderer-num-workers \
  1 \
  --enable-prefix-caching \
  --max-num-batched-tokens \
  8192 \
  --mm-processor-cache-gb \
  0 \
  --compilation-config \
  '{"cudagraph_mm_encoder": true, "encoder_cudagraph_token_budgets": [128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048], "encoder_cudagraph_max_vision_items_per_batch": 16}' \
  --limit-mm-per-prompt \
  '{"image":2,"video":0}' \
  --mm-encoder-attn-backend \
  FLASH_ATTN \
  --long-prefill-token-threshold \
  "${LONG_PREFILL_TOKEN_THRESHOLD:-1024}" \
  "$@"
