# Qwen3.5-0.8B MXFP8 Serving (v0.34.0_opt / SM120)

This directory provides launch and quantization wrappers for serving the persisted
encoder + LLM MXFP8 Qwen3.5-0.8B checkpoint on SM120 (RTX 5090).

On `0.34.0_opt`, the serving optimizations originally prototyped on `v0.29.0`
are integrated directly into vLLM core—no monkey-patch entry points are needed.
The launch script enables the opt-in LLM SwiGLU fusion:

- **Multi-process Python API parallelism**: `--api-server-count 4` in `serve.sh`.
- **Scheduling & Encoder CUDA Graph**: `--max-num-batched-tokens 8192` (also default
  for 0.8B via `vllm/engine/arg_utils.py`), automatic prefill/decode CUDA graph capture
  sizes up to 8192, and `--compilation-config '{"cudagraph_mm_encoder": true, ...}'`.
- **CPU uint8 + GPU LUT preprocessing**: both Python frontend and Rust frontend
  (`vllm-rs` with `mm_device_do_normalize=True`) send raw `uint8` image patches to
  `normalize_pixels` (`vllm/mach/mxfp6/qwen35_08b.py`,
  `vllm/mach/mxfp6/qwen35_08b_kernels.py`), avoiding CPU float32/bf16 conversion
  and halving IPC/H2D bandwidth.
- **Vision Encoder MXFP8**: 50 native SM120 vision MXFP8 linears in
  `vllm/mach/mxfp6/qwen35_08b.py` (`prepare_vision`).
- **Kernel Fusion**:
    - LLM: fused SwiGLU + MXFP8 activation quantization across all 24 MLPs
    (`vllm/mach/mxfp6/swiglu_quant.py`, supporting both `FlashInferCutlassMxfp8LinearKernel`
    and `vllm_mach`'s `Mxfp8Sm120LinearKernel`).
    - Vision encoder: fused in-place QKV bias + NeoX Q/K RoPE (`qkv_bias_rope_`),
    fused residual + bias + LayerNorm + MXFP8 quantization
    (`residual_bias_layer_norm_quant` and `residual_bias_layer_norm_merge_quant`),
    and fused bias + GELU + MXFP8 activation quantization (`bias_gelu_quant`).

## Usage

Python 4-API frontend:

```bash
CUDA_VISIBLE_DEVICES=4 PORT=8080 API_SERVER_COUNT=4 \
  PYTHON_BIN=/path/to/venv/bin/python \
  bash examples/online_serving/qwen3_5_08b_mxfp8/serve.sh
```

Rust frontend (`vllm-rs` with `uint8` GPU LUT):

```bash
CUDA_VISIBLE_DEVICES=4 PORT=8080 VLLM_USE_RUST_FRONTEND=1 \
  PYTHON_BIN=/path/to/venv/bin/python \
  bash examples/online_serving/qwen3_5_08b_mxfp8/serve.sh
```

Set `MODEL_PATH` to the persisted MXFP8 checkpoint and `PYTHON_BIN` to the
Python interpreter containing the validated vLLM and vllm-mach stack. The script
sets `VLLM_MACH_MXFP8_SWIGLU_QUANT=1` by default; set it to `0` to disable the
fusion. The default interpreter is `$VLLM_ROOT/.venv/bin/python`. For the
supported 0.8B checkpoint, startup should log `Enabled upstream MXFP8 SwiGLU
quantization for 24 MLPs`.

The fused producer matches the compiled SiLU/multiply path. With `--enforce-eager`
or the native `silu_and_mul` custom op enabled, the unfused activation rounds
SiLU to BF16 before multiplication, so logits can differ from the fused path.
Set `VLLM_MACH_MXFP8_SWIGLU_QUANT=0` when exact parity with that path is needed.

To re-export the persisted encoder + LLM MXFP8 checkpoint via `llm-compressor`:

```bash
OUTPUT_MODEL=/path/to/empty/output CUDA_VISIBLE_DEVICES=4 \
  bash examples/online_serving/qwen3_5_08b_mxfp8/quantize.sh
```

Set `LLM_COMPRESSOR_ROOT` to a compatible llm-compressor checkout containing
`examples/quantization_w8a8_mxfp8/qwen3_5_example_w8a8_mxfp8.py` and its
`.venv`. `SOURCE_MODEL` overrides the input checkpoint.

## Verified Results on RTX 5090 (0.34.0_opt)

The following results are reported by the source changes `e30e7f8666` and
`38b8ed63b0`; they were not rerun as part of this migration.

Model: `/data1/deploy/qwen3.5_cls/Qwen3.5-0.8B-query-match-vl-3class-261015-v2-mxfp8-encoder-llm`
Stack: `vllm 0.34.0`, `torch 2.14.0+cu130`, `triton 3.8.0`, `flashinfer 0.7.3`,
`mxfp6-sm120 0.3.2`, `vllm-mach 0.4.0`.

- **Throughput & Latency** (`K12_mm_data_10000_20261019/train_10000_custom-message.csv`,
  1,000 warmup + 2 × 10,000 timed requests, cache reset per round): fixed
  concurrency with a client limit of 64, not a rate-limited Poisson test. There
  was no target QPS; the source results did not record the actual request-send
  QPS or random seed. The QPS below is successful request throughput.
    - Python 4-API baseline: **`213.10 QPS`**, Pooled P99 TTFT **`644.17 ms`**
      (20,000/20,000 succeeded; R1 `212.73 QPS`, R2 `213.47 QPS`)
    - Rust frontend baseline (BF16): **`215.37 QPS`**, Pooled P99 TTFT **`600.10 ms`**
    - Rust frontend + `uint8` GPU LUT + auto Encoder CUDA Graph:
      `213.77 QPS`, Pooled P99 TTFT **`562.69 ms`**
    - Rust frontend + `uint8` GPU LUT + Vision Encoder fusion (`cudagraph_mm_encoder=true`):
      **`223.52 QPS`** (R1 `224.52` / R2 `222.53`), Pooled P99 TTFT **`548.31 ms`**
    - Rust frontend + `uint8` GPU LUT + Vision Encoder fusion (`cudagraph_mm_encoder=false`, no token-budget padding FLOPs):
      **`226.94 QPS`** (R1 `227.88` / R2 `226.01`), Mean TTFT `230.9 ms`, Pooled P99 TTFT **`553.40 ms`** (R1 `529.88 ms`)
      — **+18.9% QPS over v0.29.0 (`190.89 QPS`) and 3.09x over unoptimized (`73.39 QPS`)**
    - `mean_prompt_tokens = 1636.9393`, `completion_tokens = 2` (100% of requests)
- **Validation Accuracy** (`K12_mm_valid/validation.jsonl`, 3,386 samples):
    - Three-class: `2634 / 3202` (`82.26%`)
    - Binary: `2928 / 3386` (`86.47%`)
    - Invalid outputs: `0`
