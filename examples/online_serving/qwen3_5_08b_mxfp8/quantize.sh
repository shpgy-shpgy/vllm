#!/usr/bin/env bash
set -euo pipefail
cd "${LLM_COMPRESSOR_ROOT:-/data/lxy/llm-compressor}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python examples/quantization_w8a8_mxfp8/qwen3_5_example_w8a8_mxfp8.py \
  --model-id "${SOURCE_MODEL:-/data1/deploy/qwen3.5_cls/Qwen3.5-0.8B-query-match-vl-3class-261015-v2}" \
  --save-dir "${OUTPUT_MODEL:?Set OUTPUT_MODEL to an empty output directory}" \
  --quantize-vision --vision-quantizer flashinfer --skip-sample-generation
