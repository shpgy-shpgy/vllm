# vLLM template migration to v0.34.0

AI assistance: Codex. Local changes only; no PR, push, or deployment.

## Repositories and artifacts

- Baseline: `/data/lxy/vllm`, branch `v0.29.0`, base `98dff2a81d747d1dba01a47f939f48c3526d4206`.
- Migration: `/data/lxy/vllm-dev034-migration`, branch `dev0.34.0`, base/tag commit `62d4bc3c7e`.
- Source: `/data/lxy/vllm_template/vllm_v0.29.0_opt_overlay.patch` (304 paths). The original template was not modified.
- Results, logs, inventories and exported patches: `/data/lxy/vllm-migration-results-20261117/`.
- The migration is committed on `opt/template-sm120-v0.34.0`; the original baseline worktree retains its staged changes. `git apply --reverse --check` confirms the original overlay remains intact in the baseline.

## Migration decisions

- The v0.34 NVIDIA registry uses a new Qwen3.5 implementation. On SM120, select the upstream-retained compiled model implementation containing the transferred Mach model hooks; other NVIDIA architectures retain the new implementation. Keep the automatic CUDA-graph policy consistent with that selection. Explicit `VLLM_USE_BREAKABLE_CUDAGRAPH` still takes precedence.
- Validate installation using runtime receipts: 2B has 96 native layers and ordered/mixed GDN; 4B has 128 native layers, 23 parallel-projection layers and 32 norm/quant/GateUp layers.
- Port KV planning to `kv_cache_planning` and its global-group argument. Recalculate extensible-cache warmup capacity after deferred GDN scratch allocation.
- Preserve the new checkpoint-aware GDN prefill path and its exponentiated decay contract; add indexed BF16 state-pool reuse only for the supported geometry. Preserve strided/padded Mamba index inputs and graph replay.
- Adapt FlashInfer metadata/layout and draft decode APIs, quantization keys, V2 logits processor state and sampling. Guard custom sampler subclasses, explicit seeds, processed scores, trace replay, thinking budgets and sampling masks before bypassing ordinary sampling.
- Keep upstream ASGI empty-response semantics on disconnect while awaiting handler cancellation and releasing tracked load; retain upstream deadline support from the overlay.
- The ten removed V1 runner/sampler/proposer files are not resurrected. Their active functionality is retained in V2 counterparts; the per-file disposition is recorded in `migration-inventory.csv`.
- Source hashes protecting ordered GDN were reviewed and updated for the migrated implementations; unknown drift still fails closed.

## Measurement

RTX 5090, one GPU (physical GPU 5 for every reported before/after run), TP1, BF16 SSM and KV, FlashInfer, prefix caching disabled, max model length 8192, max sequences 64, max batched tokens 8192, GPU utilization target 0.8. Graph sizes: 1,2,4,8,16,24,32,48,64. Torch 2.13.0+cu130, Triton 3.7.1, FlashInfer 0.6.18, mxfp6-sm120 0.2.1, transformers 5.15.0, numpy 2.2.6.

Inherited template controls include `VLLM_HYBRID_NVFP4_LM_HEAD=1`, candidates=128 and FlashInfer top-k=1. The approximate lm-head path is therefore part of both measurements. Full environment and dispatch receipts are in JSON. `VLLM_XID_MONITOR=off`, `OMP_NUM_THREADS=1`.

Each prefill case has one warmup then three repetitions. Reported input throughput is input tokens / wall time of offline generate with one output token; it includes engine overhead. Decode uses 3000 prompt tokens and 256 outputs. Its separate steady-batch window starts after every request emits its first token and ends at the first completion, so it measures context approximately 3000–3255 without chunked-prefill time or shrinking batches. Reported values are medians over three repetitions. This is an offline fixed-batch comparison, not an online arrival-rate benchmark.

Canonical data: `029-{2,4}b-final.json` and `034-{2,4}b-routed.json`. Earlier `debug`, `compiled` and initial `034-2b-final` artifacts are diagnostic runs before the model-entry fix; do not use them as final migration results. The `initial-invalid-ttft` artifact contains an invalid mixed-clock TTFT and is excluded. Nsight attempts did not produce usable reports; no conclusion is based on them.

## Performance

| Model | Batch | Prefill 2048 tok/s before → after | Change | Prefill 4096 tok/s before → after | Change | Decode tok/s before → after | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2B | 1 | 56204 → 59792 | +6.38% | 106298 → 109552 | +3.06% | 567.46 → 578.92 | +2.02% |
| 2B | 16 | 124101 → 127770 | +2.96% | 126255 → 128781 | +2.00% | 6998.25 → 7029.04 | +0.44% |
| 2B | 32 | 129710 → 133346 | +2.80% | 126448 → 128711 | +1.79% | 11439.58 → 11310.68 | -1.13% |
| 4B | 1 | 37167 → 40014 | +7.66% | 50516 → 51665 | +2.27% | 300.88 → 310.28 | +3.12% |
| 4B | 16 | 55474 → 56451 | +1.76% | 52622 → 53459 | +1.59% | 3419.33 → 3484.25 | +1.90% |
| 4B | 32 | 55701 → 56629 | +1.67% | 52174 → 52977 | +1.54% | 5301.93 → 5372.46 | +1.33% |

## Model evaluation

The first 64 GSM8K test questions use the repository helper, five-shot completion prompts, greedy decoding, 1024 output-token limit and a stop before the next Question. Both versions use identical labels and prompts. Scores are small-sample diagnostics, not proof of full-set accuracy parity.

| Model | Correct before → after | Correct → incorrect | Incorrect → correct |
|---|---:|---:|---:|
| 2B | 33/64 → 33/64 | 6 | 6 |
| 4B | 39/64 → 37/64 | 14 | 12 |

Four fixed English/Chinese texts are also evaluated at batch 1/16/32 with prompt and output logprobs. Repeating each case within either version produced identical outputs, but outputs and prompt logprobs differ across versions. The full differences are in `summary.json` and the canonical JSON files. In particular, 4B loses two correct GSM8K answers on this subset; accuracy parity has not been established.

## Validation

- Final combined runtime/sampling/cancellation/allreduce suite: 302 passed (`tests034-final.log`).
- GDN metadata and aligned index cases: 168 passed as part of the sampling run; no tolerance relaxation.
- Compact top-k/top-p and existing sampler kernel suite: 159 passed (`tests034-topk.log`).
- GDN output-buffer and API suite after the decay-contract port: 82 passed (`tests034-api-gdn.log`).
- Adapted FP8 attention, Xid monitor and vocab sampling suites: 84 passed (`tests034-adapt-final.log`).
- Native/Mach/LM-head kernel suite: 322 passed, 4 existing skips; the two indexed-prefill failures were fixed and retested. Two remaining legacy GDN tests fail in the original 0.29 overlay as well (`tests029-legacy-gdn.log`): they pass bare object/SimpleNamespace configs without the fields required by auto admission. They were not hidden, skipped or weakened.
- Other FP8/compiler/runtime tests: 110 passed initially; the 20 interface-fixture failures were ported and retested in the 84-pass suite.
- Ruff check and format hooks passed on all changed Python files; compileall passed. Four whitespace notices in `git diff --check` are context lines inside the inherited FlashInfer patch artifact, which is retained byte-for-byte.
- Final smoke runs assert successful generation and runtime installation counts after formatting/source-hash updates (`final-smoke-{2,4}b.json`).

The focused GPU validation covers the requested 2B/4B TP1 paths. Dense27B, MoE, TP2, other GPU architectures, vision inputs, distributed serving and container builds were not fully evaluated here. No model weights were modified.

## Reproduce

Run from the chosen worktree, using its `.venv/bin/python` and matching compiled vLLM extensions:

```bash
CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 \
VLLM_XID_MONITOR=off VLLM_USE_V2_MODEL_RUNNER=1 \
VLLM_HYBRID_NVFP4_LM_HEAD=1 \
VLLM_HYBRID_NVFP4_LM_HEAD_CANDIDATES=128 \
VLLM_HYBRID_NVFP4_LM_HEAD_USE_FLASHINFER_TOPK=1 \
VLLM_MACH_GDN_REQUIRE_PRECOMPILED=1 VLLM_QWEN3_5_FUSED_AR_NORM=1 \
VLLM_USE_DEEP_GEMM=0 \
.venv/bin/python benchmarks/kernels/benchmark_template_migration.py \
  --model /data1/models/Qwen3.5-2B-MXFP8 --output result-2b.json
```

Repeat with the 4B path. Use the same physical GPU and keep other work off it. Initial GPU 2/3 attempts were discarded when unrelated jobs occupied those devices.
