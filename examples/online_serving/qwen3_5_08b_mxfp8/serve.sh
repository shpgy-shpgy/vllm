#!/usr/bin/env bash
set -euo pipefail
# Serve Qwen3.5-0.8B MXFP8 (persisted vision + LLM W8A8) on SM120.
# All 0.8B runtime optimizations (GPU uint8 normalization LUT on both Python and
# Rust frontends, 50 native vision MXFP8 linears, vision QKV bias+RoPE /
# residual+bias+LayerNorm+quant / GELU+quant fusion, and LLM SwiGLU quantization
# fusion) activate automatically on v0.34.0_opt.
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

USE_RUST="${VLLM_USE_RUST_FRONTEND:-0}"
CUDAGRAPH_MM_ENCODER="${CUDAGRAPH_MM_ENCODER:-false}"

EXTRA_ARGS=()
if [[ "$USE_RUST" == "1" ]]; then
  API_COUNT="${API_SERVER_COUNT:-1}"
else
  API_COUNT="${API_SERVER_COUNT:-4}"
  EXTRA_ARGS+=(--renderer-num-workers 1 --mm-processor-cache-gb 0)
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
  "${MAX_NUM_SEQS:-160}" \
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
  "$API_COUNT" \
  --no-enable-log-requests \
  --disable-uvicorn-access-log \
  --enable-prefix-caching \
  --max-num-batched-tokens \
  "${MAX_NUM_BATCHED_TOKENS:-16384}" \
  --compilation-config \
  "{\"cudagraph_mm_encoder\": ${CUDAGRAPH_MM_ENCODER}}" \
  --limit-mm-per-prompt \
  '{"image":2,"video":0}' \
  --mm-encoder-attn-backend \
  FLASH_ATTN \
  --long-prefill-token-threshold \
  "${LONG_PREFILL_TOKEN_THRESHOLD:-0}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
