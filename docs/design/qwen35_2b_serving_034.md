# Qwen3.5-2B MXFP8 serving performance on v0.34.0

Date: 2026-11-18. AI assistance: Codex. Local benchmark; no upstream PR or push.

Tested source: `opt/template-sm120-v0.34.0` at `bdd6f636c2a79e2808aa9670983d71f2607c176a`.

## Configuration and protocol

- One RTX 5090 (physical GPU 5), TP1; `/data1/models/Qwen3.5-2B-MXFP8/`.
- MXFP8 weights, BF16 activations, BF16 SSM, BF16 KV, FlashInfer attention.
- MTP disabled (`speculative_config=None`); hybrid NVFP4 K128 head and head CUDA graphs enabled.
- Template `run.sh` capture sizes through 2048; model length 32768, max sequences 64, batched tokens 2048, GPU memory utilization 0.9.
- Prefix caching disabled to match the reference workload; extensible KV cache explicitly disabled (see limitation below).
- Torch 2.13.0+cu130, Triton 3.7.1, FlashInfer 0.6.18, mxfp6-sm120 0.2.1.
- Unmodified reference streaming client copied from `/data1/lxy/vllm-mach/src/vllm_mach/mxfp8/benchmark.py`; greedy requests, 3000 input tokens, exactly 1000 output tokens, ignore EOS.
- Per point: independent C-request prewarm with 256 outputs, internal C-request warmup with 128 outputs, then scored requests. C4/16/24/32/48/64 score 40/160/120/160/240/320 requests per round.
- Two complete rounds on the same service. C1 is supplementary, with 20 scored requests per round and otherwise the same contract. Startup, compilation and warmup excluded.
- Uniform prompt IDs in [1000, 240000), contract seed 20260924 and request seed base 2026092400. Throughput pools total completion tokens divided by total scored duration.

## Results

Reference: `/data1/lxy/vllm-mach/docs/performance.md`, 2B MXFP8 BF16 SSM column, backed by `docs/data/evidence-vllm033/two_b_bf16_final.json`. Reference throughput pools its B0/B1 windows.

| Concurrency | Current output tok/s | Reference output tok/s | Change | Mean TTFT ms | Mean TPOT ms | Round 1 / round 2 tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 439.47 | n/a | n/a | 58.41 | 2.219 | 439.62 / 439.31 |
| 4 | 1678.23 | 1884.69 | -10.95% | 86.23 | 2.299 | 1670.91 / 1685.61 |
| 16 | 5052.65 | 5381.75 | -6.12% | 108.01 | 3.059 | 5054.95 / 5050.35 |
| 24 | 6579.49 | 7018.89 | -6.26% | 150.15 | 3.492 | 6587.16 / 6571.85 |
| 32 | 7649.58 | 8007.86 | -4.47% | 181.52 | 3.992 | 7692.20 / 7607.43 |
| 48 | 9221.50 | 9395.60 | -1.85% | 232.34 | 4.956 | 9218.71 / 9224.30 |
| 64 | 10243.78 | 10334.42 | -0.88% | 278.16 | 5.944 | 10248.17 / 10239.40 |

All 2120 scored requests passed exact input/output token accounting, with zero failed scored requests in the fixed-cache runs. All 756 warmup requests also succeeded. This is a random-token performance workload, not a model-quality evaluation.

TTFT includes admission, scheduling, prefill and service overhead; TPOT is response-end minus first text event divided by 999. These are serving metrics, not isolated prefill/decode kernel timings. The earlier migration report used offline fixed batches and 256 output tokens and is not directly comparable.

| Concurrency | Current / reference TTFT ms | Current / reference TPOT ms |
| ---: | ---: | ---: |
| 4 | 86.23 / 109.69 | 2.299 / 2.014 |
| 16 | 108.01 / 131.82 | 3.059 / 2.841 |
| 24 | 150.15 / 187.94 | 3.492 / 3.226 |
| 32 | 181.52 / 210.26 | 3.992 / 3.778 |
| 48 | 232.34 / 278.35 | 4.956 / 4.814 |
| 64 | 278.16 / 333.74 | 5.944 / 5.833 |

## Comparison limits and startup failure

The reference is vLLM 0.33 / Torch 2.14 / Triton 3.8, Triton attention, max sequences 160, model length 16384, 19 GiB KV budget and production projection PDL. This run uses the migrated template stack and FlashInfer, max sequences 64 and native projection PDL off. Full checkpoint byte identity with the published reference has not been established. Differences describe complete configurations, not an isolated vLLM migration effect.

The initial run with v0.34 extensible KV cache enabled failed during prewarm: final cache sizing changed an SSM view from 4616 to 4300 pages and `two_b_ordered_gdn.py` could not find its scratch key. No scored result from that attempt is included. `--no-enable-extensible-kv-cache` keeps the fixed pool lifecycle used by the original template. The throughput table above used that workaround. A subsequent fix rebinds ordered GDN scratch views when the extensible cache commits its final page count, preserving the addresses used by captured CUDA graphs.

This historical run used 96 native MXFP8 layers, BF16 ordered GDN, mixed GDN dispatches, fused SwiGLU and the exact-2048 graph policy. Current 2B and 4B MXFP8 serving use vLLM graph dispatch. The legacy VLLM_MACH_MXFP8_GRAPH_POLICY launch option is ignored. With a 2048-token prefill budget, include 2048 in the PIECEWISE capture sizes so prefix-aligned chunks such as 1920 and 2040 tokens can pad to that graph and replay. Python counters record eager dispatch/capture construction and do not count graph replays.

## Artifacts and reproduction

Artifacts: `/data/lxy/vllm-perf-2b-20261118/` contains `serve.sh`, `config.json`, `metadata.json`, `source_hashes.json`, the copied reference client, both complete rounds with per-request records, C1 rounds, startup/final worker receipts, `comparison.json`, server/client logs, and the excluded `failed-extensible-cache/` attempt.

Run `bash /data/lxy/vllm-perf-2b-20261118/serve.sh` to start the measured configuration. It binds localhost port 18135 and selects GPU 5; ensure that GPU is idle. Run the copied client using the repository virtual environment and a new output directory:

```bash
.venv/bin/python /data/lxy/vllm-perf-2b-20261118/benchmark_reference_client.py \
  --base-url http://127.0.0.1:18135 --model q35-2b-study \
  --outdir /data/lxy/qwen35-2b-new-round
```

The measured runtime uses the matching v0.34 compiled extensions; replaced local v0.29 artifacts were backed up under `runtime-backup/`. Model weights and tracked runtime source were not changed by this benchmark.

## Extensible cache and GEMM verification

With extensible KV caching enabled, the fixed worker completed all 1,040 scored requests at C4/16/24/32/48/64 with 3,000 input and 1,000 output tokens. Twenty additional C1 requests produced exactly the same decoded text as the earlier fixed-cache run. The final worker receipt showed BF16 ordered GDN ready with 4,294 pages.

The service prepared native MXFP8 GEMM for 96 projections with PDL off. To identify the CUDA kernels, we profiled the same prequantized 2B projection operator on an RTX 5090 at five projection shapes. M denotes the actual GEMM row count, which may differ from client concurrency. M=1, 16 and 32 selected `mxfp8_small_batch::gemm` for all five shapes. At M=64 the dispatch included `mxfp8_small_batch::gemm`, `mxfp8_eightwarp::gemm`, `mxfp8_occupancy::gemm` and CUTLASS depending on N and K. M=2048 used CUTLASS SM120 block-scaled GEMM across the five shapes. The hybrid vocabulary head uses its own path.

The per-shape CUDA kernel names, benchmark windows and post-run worker receipt are under `/data/lxy/gdn-rebind-validation/` in `kernel-names.json`, `serving/sixpoint.json` and `receipt.json`.

## Same-card throughput retest after the ordered GDN fix

On 2026-11-18, commit `ac5e2b97c3` ran on physical RTX 5090 GPU 5 with extensible KV caching enabled (4,294 blocks, 15.73 GiB). The 0.33.0 comparison comes from the supplied `0.33.0_opt` snapshot at `4ba787ec99` with the benchmark’s GDN signature fix. Both runs used the same GPU UUID, checkpoint and tokenizer, Torch 2.13.0, FlashInfer 0.6.18, TP1, BF16 SSM/KV, an NVFP4 K128 hybrid head, and MTP disabled. The 0.33.0 service used a different KV layout and memory budget.

For each point, both runs used matching request contracts and prompt token ID hashes for scored and prewarm phases. All 2,120 scored requests and 756 warmups passed the per-request token checks. The 0.34.0 server recorded 2,876 length completions and zero preemptions. Throughput pools output tokens over the duration of both scored windows.

| C | 0.33.0 measured tok/s | 0.34.0 retest tok/s | Change | Previous 0.34.0 fixed-cache tok/s | Retest rounds tok/s | Mean TTFT ms (0.33 / 0.34) | Mean TPOT ms (0.33 / 0.34) |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 541.31 | 437.96 | -19.09% | 439.47 | 437.62 / 438.30 | 62.10 / 60.14 | 1.787 / 2.225 |
| 4 | 2015.99 | 1672.22 | -17.05% | 1678.23 | 1670.80 / 1673.64 | 93.59 / 86.65 | 1.892 / 2.307 |
| 16 | 5744.59 | 4871.56 | -15.20% | 5052.65 | 5032.41 / 4720.67 | 128.43 / 149.19 | 2.657 / 3.135 |
| 24 | 7357.54 | 6407.55 | -12.91% | 6579.49 | 6544.88 / 6275.87 | 172.75 / 173.28 | 3.084 / 3.567 |
| 32 | 8503.01 | 7545.71 | -11.26% | 7649.58 | 7634.04 / 7459.41 | 199.00 / 192.19 | 3.557 / 4.038 |
| 48 | 10037.48 | 8942.27 | -10.91% | 9221.50 | 9241.44 / 8661.87 | 250.98 / 268.26 | 4.517 / 5.082 |
| 64 | 10992.22 | 10127.46 | -7.87% | 10243.78 | 10234.10 / 10023.03 | 290.25 / 308.10 | 5.510 / 5.985 |

Round 2 was 6.27% below round 1 at C48 and 6.19% below at C16. The measured rates include that variation. Average TPOT was higher on 0.34.0 at every point. Its mean TTFT was lower at C1, C4 and C32.

Raw measurements, metrics, receipts and launch scripts are in `/data/lxy/qwen2b-throughput-gpu5-5sNmkN/`. The 0.33.0 source report and per-request data are in `/data/luyufan/qwen35-2b-v033-20261118.edombR/`.

## Greedy output-head dispatch with an explicit request seed

The streaming benchmark sends a seed with every greedy request. In the 0.33.0 worker, the general compact sampler declines an explicit seed, then the dedicated hybrid NVFP4 sampler handles the request and replays the greedy head graph. In the original 0.34.0 worker, that second admission path is absent. An explicit seed therefore selected the full BF16 vocabulary projection followed by the regular sampler. Both workers had already prepared the K128 head graph and the 96 native MXFP8 backbone projections.

On the same running 0.34.0 server before the fix, four alternating windows per concurrency (seed, no seed, no seed, seed) used identical prompt IDs, greedy sampling and 3,000/1,000 tokens. Omitting the seed raised throughput by 24.14% at C1, 22.58% at C4, 17.27% at C16, 12.29% at C32 and 8.75% at C64. These shorter diagnostic windows used at least four requests or twice the concurrency per window. The native GEMM call receives activation, weights, scales, workspace and launch options. It receives no request seed. The worker probes on 0.33.0 and the updated 0.34.0 reported batch invariance and PyTorch deterministic algorithms disabled.

A separate 3,000-input, 128-output request probe counted calls after startup. With a seed, 0.33.0 returned token IDs from 129 greedy graph replays. Original 0.34.0 made 129 full-head calls and zero greedy graph replays. With the seed omitted, it returned token IDs from 129 greedy graph replays. The updated 0.34.0 returned token IDs from 129 replays in both cases. The two updated probe responses contained identical text. Hybrid greedy selects the best BF16-refined token among 128 candidates. A candidate set can omit the full-vocabulary winner.

Commit `adf513b0bc` admits explicit seeds for the non-speculative hybrid NVFP4 greedy path. The complete same-card retest retained the client seeds. The following rates pool two rounds of 3,000-input, 1,000-output requests on physical GPU 5. Throughput is output tokens/s.

| C | 0.33.0 | 0.34.0 before | 0.34.0 updated | Change vs before | Change vs 0.33.0 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 541.31 | 437.96 | 544.36 | +24.29% | +0.56% |
| 4 | 2015.99 | 1672.22 | 2038.75 | +21.92% | +1.13% |
| 16 | 5744.59 | 4871.56 | 5867.58 | +20.45% | +2.14% |
| 24 | 7357.54 | 6407.55 | 7439.87 | +16.11% | +1.12% |
| 32 | 8503.01 | 7545.71 | 8588.58 | +13.82% | +1.01% |
| 48 | 10037.48 | 8942.27 | 10188.80 | +13.94% | +1.51% |
| 64 | 10992.22 | 10127.46 | 11075.43 | +9.36% | +0.76% |

All 2,120 scored requests and 756 warmups passed token accounting. The prompt and contract hashes matched both historical runs. Host-side instrumentation recorded 127,430 greedy head calls, each returning a token batch through graph replay, and zero full-head projections during the benchmark. Counts are batched calls and include warmups.

Raw data, counters, scripts and per-point text comparisons are in `/data/lxy/qwen2b-decode-attribution-DgKYES/`. The previous same-card throughput table describes the pre-fix worker.

## CPU overlap during steady decode with prefix caching

Measured at `f4edf2e144` on one RTX 5090 with Qwen3.5-2B MXFP8, TP1,
BF16 KV and SSM, MRV2, FlashInfer, greedy K128 hybrid head, and speculative
decoding disabled. Each window submitted 64 random 3,000-token prompts
and generated 1,000 tokens per request. Steps 241 through 880 each scheduled
one token for each of 64 existing requests. All 640 steps used FULL replay.
The delay sweep used the same prompts within each round, reset the prefix
cache before each window, and reversed the order for the second round.
The request counters recorded zero prefix hits and zero preemptions.

| Extra scheduling-thread work per step (ms) | Mean decode interval (ms) | Mean wait for the previous output (ms) |
| ---: | ---: | ---: |
| 0.0 | 4.200 | 1.161 |
| 0.5 | 4.200 | 0.648 |
| 1.5 | 4.557 | 0.026 |

The extra work was a busy loop immediately after scheduling, before
`execute_model`. CUDA events on the compute stream measured the interval
between consecutive sampling submissions completing on that stream.
Without injected work the engine thread spent 0.639 ms scheduling,
1.149 ms in model execution and submission, 0.580 ms in sampling and
submission, and 0.471 ms applying the previous output. The 1.161 ms output
wait consumed only 0.039 ms of thread CPU. With two batches in flight,
the engine can enqueue the next step before consuming the previous result.

A separate same-process ABBA test forced every request through the ordinary
slot allocator, then restored the zero-resource-delta shortcut from
`bd8f25ba6b`. Each window used the same prompt hash. The shortcut cut
scheduling thread time from 1.106 to 0.645 ms/step. The decode intervals
were 4.210 and 4.211 ms respectively. This saves CPU capacity even when the
GPU determines the token interval.

A separate 100-step Python profile counted 12,800 coordinator
`cache_blocks` calls, 100 `reusable_decode_requests` scans, and nine
`allocate_slots` calls. Both scheduling and output finalization check
cache publication. A boundary-aware publication check is a candidate for
reducing host work if it preserves delayed hashes, pending GDN checkpoints
and request resumption. The profile also showed runner input preparation
and hybrid attention metadata construction on every step.

With prefix caching disabled, two event-timed windows averaged 4.202 ms/step.
Scheduling used 0.431 ms of thread CPU and applying outputs used 0.307 ms.
Across scheduling, execution, sampling and output updates, enabling prefix
caching added about 0.53 ms of CPU work per step at the same decode rate.

Separate CUPTI traces measured the union of kernel, memcpy and memset intervals
on all streams. Each trace covered 63 consecutive steady decode intervals.

| Prefix caching | GPU active (ms/step) | Gap (ms/step) | Full interval (ms/step) |
| --- | ---: | ---: | ---: |
| On, first capture | 4.065 | 0.133 | 4.198 |
| On, second capture | 4.066 | 0.111 | 4.177 |
| Off | 4.079 | 0.068 | 4.147 |

For the backbone replay, the time from `cudaGraphLaunch` entry to the first
kernel averaged 0.65–0.80 ms with caching and 2.01 ms without it. The GPU
was idle immediately before that kernel for only 0.051–0.071 ms with caching
and 0.002 ms without it. Earlier submission can increase the time spent
queued behind GPU work. In both configurations the largest individual GPU
cost was the full-attention `kernel_mha` at about 1.60 ms/step. These
measurements apply to stable C64 decode. End-to-end throughput also includes
prefill, mixed steps and changes in batch occupancy.

The host-local reproduction command is
`bash /data/lxy/qwen034-decode-overlap-BN513Z/reproduce.sh`.
Per-step CPU and event timings, profiler traces and the function profile
are in the same directory.

## Decode metadata and scheduler overlap on a smaller model

The runner can reuse the one-logit-per-request offsets and zero local
positions. The hybrid attention builder can use the existing CPU prefill flags
when the batch has no padding. FlashInfer can derive the one-token query width
from the supplied maximum query length. These changes shorten input preparation
before graph replay.

On the 2B MXFP8 workload above, a same-process baseline/change/change/baseline
comparison at C64 measured mean GPU gaps of 0.097/0.069/0.070/0.088 ms per
step. GPU active time was 4.056–4.068 ms/step. The 302 cold and repeated
generation results matched token for token and the prefix-hit counts matched.
Two separate seven-point service sweeps used fresh processes, the same random
prompts in corresponding windows, and two rounds per point. Throughput here
includes prefill and batch turnover.

| Concurrency | Prefix caching on, before | On, updated | Off, updated |
| ---: | ---: | ---: | ---: |
| 1 | 551 | 554 | 552 |
| 4 | 1,999 | 2,030 | 2,052 |
| 16 | 5,528 | 5,549 | 5,890 |
| 24 | 6,917 | 6,975 | 7,473 |
| 32 | 7,901 | 7,930 | 8,615 |
| 48 | 9,241 | 9,300 | 10,196 |
| 64 | 9,987 | 10,059 | 11,098 |

Qwen3.5-0.8B was measured separately on physical RTX 5090 GPU 6 with BF16
weights, KV and SSM, TP1, hybrid greedy K128, prefix caching on and no MTP.
The FP8_BLOCK checkpoint encountered an NVIDIA Xid 31 during compilation.
BF16 shared GDN cache groups needed the generic per-group aligned index path
so that graph capture could update each group's block table.

With 3,000 input and 1,000 output tokens, each CPU timing window covered
640 one-token FULL replay steps at fixed occupancy. CUDA events measured
the interval between consecutive steps. The busy loop ran on the engine
thread immediately before model submission. All event timings below preceded
profiler activation.

| C | Step (ms) | Schedule + output update CPU (ms) | Execute + sample CPU (ms) | Output wait (ms) | Step with extra 0.5 ms host work (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.780 | 0.120 | 1.499 | 0.017 | 2.272 |
| 16 | 2.459 | 0.364 | 1.551 | 0.385 | 2.597 |
| 64 | 3.796 | 1.110 | 1.641 | 0.851 | 3.814 |

At C64 an experiment skipped repeated cache publication and slot checks
away from block boundaries in the closed cohort. A preceding validation
window checked all 30,876 reuse decisions and 61,752 early publication
returns against the ordinary implementation. Combined scheduling and update
CPU fell from 1.109 to 0.914 ms/step. Waiting rose from 0.858 to 1.056 ms,
and mean step time changed from 3.795 to 3.788 ms. This shortcut was only
used in the experiment. It assumes stable membership, no preemptions, and
the tested cache layout.

At C1 the engine exposed almost all injected host work on the critical path.
Even eliminating the measured scheduling and output-update CPU entirely would
save at most 0.120 ms/step with the rest of the pipeline fixed. Runner
preparation, GPU submission, sampling and their dependencies remain relevant
for a native implementation. At C64, lowering KV management cost mainly
freed CPU capacity. Two CUPTI captures per concurrency corroborated the
presence of device gaps, but tracing slowed the C1 step to 2.76–2.81 ms.
Use the unprofiled CUDA-event intervals for estimates of serving impact.

Raw data and scripts are in `/data/lxy/qwen034-gpu-idle-qp65UY/` and
`/data/lxy/qwen034-bs-throughput-JaUG0t/`.

## Isolating the cost of prefill chunk alignment at C64

On runtime commit `a615f40634`, a third configuration kept prefix caching
off and applied only the scheduler's prefill split from the cache-on run.
The split used the recorded 320-token block and checkpoint settings. The
allocator, GDN state layout and model runner retained their cache-off settings.
All configurations used the same physical RTX 5090, matched random prompts,
3,000 input and 1,000 output tokens, and two rounds of 320 scored requests.
Prefix hits and preemptions were zero. The following times are averages in
seconds per round. CUDA events measured the time between sampling completions
and therefore include host submission gaps.

| Prefix caching | Prefill split | Output tok/s | End to end | Mixed steps | Mixed time | Pure decode time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Off | Default | 11,108 | 28.809 | 482 | 9.270 | 19.408 |
| Off | Matched | 10,987 | 29.126 | 532 | 9.746 | 19.247 |
| On | Default (align) | 10,074 | 31.765 | 532 | 12.436 | 19.182 |

For this intervention, the split accounts for 0.317 s of the 2.955 s extra
wall time (10.7%). The remaining 2.639 s appears when enabling caching at the
aligned split. Closing the loop on 320 streaming requests allows arrival and
retirement timing to vary. A separate fixed cohort of 64 requests matched all
1,105 ordered steps in each of two rounds, including the sorted per-row
context lengths and query widths, graph modes and padded graph sizes. Its
104 mixed steps took 1.812 s with caching off and 2.354 s with caching on.
The 999 pure decode steps took 4.090 and 4.072 s respectively.

In a separate prefill-only run, the matched split reproduced the cache-on
sequence exactly in both rounds: 96 steps at 1,920 and 192 at 2,040, all
replayed at 2,048. The ordinary cache-off split produced 281 at 2,048 and
one at 512. In the streaming test, common mixed shapes after alignment
included 1,720 prompt plus 61 decode tokens (graph size 1,792), and 1,920
plus 61 (graph size 2,048).

Two CUPTI windows at identical mixed shapes each saw 624 graph launches in
24 steps with either cache setting. Relative to matched cache-off, GPU active
time increased by 0.44 and 0.64 ms/step, and gaps across GPU streams increased
by 7.10 and 6.84 ms/step. The profiler inflates absolute gaps. With both Mach
ordered and mixed GDN disabled, the cache-off matched run still took only
9.787 s in mixed steps, compared with 12.436 s for cache-on.

Direct engine-thread timers without CUPTI covered two windows of 64 matched
mixed steps. Compared with that same Mach-disabled control, GDN core CPU time
summed over 18 layers rose from 11.53 to 15.09 ms/step. The cache-on checkpoint
path gathered initial states, exported checkpoints and scattered final states
once per layer, costing 0.97, 1.01 and 1.13 ms of thread CPU per step. The
control instead spent 0.63 ms zeroing uninitialized indexed states. FlashInfer
prefill wrapper CPU time rose from 3.98 to 4.62 ms. These timings measure host
work and include nested calls. They should not be added to CUDA kernel times.

Raw step shapes, phase totals, kernel breakdowns and host timers are under
`/data/lxy/qwen034-current-gap-vVcbTa/`. The shape override was confined to
the measurement process.

## Reducing GDN checkpoint work in mixed batches

On the RTX 5090, the SM120 FlashInfer kernel can update the BF16 recurrent
state pool by index while emitting a separate FP32 intermediate checkpoint.
Previously, requesting a checkpoint disabled indexed state updates. Each
of the 18 GDN layers gathered the live states, converted them to FP32 and
scattered the final states back into the pool. The exporter also dispatched
512 thread blocks per request for this model, including one-token decode
rows with no internal checkpoint. For one prefill and 61 decodes that meant
31,744 thread blocks per layer. Exporting the prefill row takes 512.
The convolution checkpoint uses its absolute offset in the original input.
The prefill kernel uses offsets relative to the prefill slice.

The following are mean sampling-completion intervals on physical GPU 5.
Each row pairs steps by request context lengths, query widths, graph mode
and padded token count across two rounds. C64 served random 3,000-token
prompts with 1,000 generated tokens, TP1, BF16 SSM, greedy K128 hybrid
head, and MTP disabled. The pure-prefill probes requested one output token.
Independent 960-, 480- and 256-token prompts provide additional batch sizes.

| Prefill tokens and rows | Decode rows | Matched steps | Before (ms) | After (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1,920 | 0 | 192 | 16.916 | 16.928 |
| 1 × 2,040 | 0 | 192 | 17.645 | 17.727 |
| 960 + 1,080 | 0 | 192 | 18.561 | 17.765 |
| 2 × 960 | 0 | 510 | 18.315 | 16.393 |
| 4 × 480 | 0 | 254 | 20.454 | 18.699 |
| 8 × 256 | 0 | 126 | 16.833 | 17.152 |
| 1 × 1,920 | 61 | 90 | 23.680 | 21.688 |
| 1,720 across 2 rows | 61 | 51 | 23.157 | 20.919 |

The fixed 64-request cohort matched all 1,105 ordered steps in each round.
Its mixed steps averaged 23.006 ms before and 20.615 ms after. Pure decode
averaged 4.085 ms in both cases. Two rounds of 320 continuously replenished
requests improved from 10,062 to 10,428 output tokens/s. Mean TTFT fell
from 376 to 341 ms. The optimized runs reached 10,431 and 10,425 tokens/s.
An earlier optimized pair overlapped a separate service startup and reached
10,374 and 9,801 tokens/s. Both of those rounds were repeated for the table.

In a separate 64-step mixed window, engine-thread CPU time in execute_model
fell from 20.17 to 18.35 ms/step. The gather and scatter calls disappeared.
FlashInfer prefill wrapper CPU fell from 4.62 to 4.15 ms and checkpoint
export still used 0.98 ms/step. The indexed path spent 0.63 ms/step zeroing
uninitialized state slots. Function timers are nested.

For CP and non-CP FlashInfer, the indexed and packed reference operations
produced bit-identical activations, BF16 live states and FP32 checkpoints.
Unselected slots and their padding were also identical. Twelve serial
cache probes produced the same token IDs and hit counts before and after.
A second eight-request batch mixed prefills and decodes before replaying
each prompt and a sibling differing at the final token. All 16 probes
reused 2,880 tokens and all 24 output sequences matched the baseline.

Host-local commands, per-step data, request hashes and parity results are in
`/data/lxy/qwen034-mixed-fix-WudDHD/`. Run `compare.py` there with the
repository virtual environment to regenerate the comparisons.

The 64-row engine-thread window had the same per-request shapes as the
earlier aligned, cache-off control with ordered and mixed Mach GDN disabled.
Optimized cache-on spent 6.44 ms in the FlashInfer prefill layer wrapper,
versus 4.83 ms in that control. Of this 1.61 ms difference, 0.98 ms was
checkpoint export and 0.20 ms was inside the FlashInfer call wrapper. The
whole execute_model difference in those windows was 2.45 ms. These CPU
times do not determine how much of each call overlaps GPU execution.

On the same day, cache-off with its prefill split forced to the cache-on
shape reached 10,964 output tokens/s. Native cache-off reached 11,096.
The optimized cache-on run was 4.88% below the shape-matched control and
6.02% below native cache-off. On all 208 shape-matched cohort mixed steps,
the cache-off mean was 17.353 ms, leaving 3.262 ms/step after the change.
All 1,998 pure decode steps averaged 4.089 ms with cache off.

Each 320-request cache-on round contained 532 mixed steps. Their combined
time fell from 12.476 to 11.339 seconds per round. Pure decode took 19.183
and 19.196 seconds respectively. The 1.137 seconds saved in mixed work
accounts for the 1.12 seconds saved end to end.

A four-way ablation in one cache-on server toggled live-state indexing and
the export grid independently. The fixed cohort's mixed steps averaged
23.14 ms for the previous path, 22.67 ms for the smaller export grid alone,
20.49 ms for indexed states alone and 21.04 ms for both. Each configuration
ran twice, reversing the order in the second round. The indexed path accounts
for most of the improvement. Reducing the grid saved 0.47 ms with packed
states. The indexed path showed no further consistent latency gain from
reducing the grid (20.56 and 21.52 ms combined versus 20.50 and 20.47 ms
with indexing alone).

## Sharing 1,000 prompt tokens with prefix caching enabled

Commit `c4c9649f9a` served Qwen3.5-2B MXFP8 on physical RTX 5090 GPU 5.
Each request shared the first 1,000 token IDs, supplied 2,000 private random
token IDs and generated exactly 1,000 tokens. The first private token differed
across every request in a run. TP1, BF16 SSM, greedy K128 hybrid head, MTP
disabled, 64 maximum sequences and a 2,048-token scheduler budget matched
the mixed-batch study above. Throughput counts output tokens only.

Each point ran twice with different seeds, reversing concurrency and cache
priming order. The two cache conditions used identical prompts within a
round. Both started from a reset cache after an unrelated GPU warmup. The
primed condition sent the 1,000-token prefix alone with one output token
before timing. The cold-start column includes cache construction and reuse
within the measured stream. TTFT and TPOT are request means.

| Concurrency | Requests per round per condition | Cold-start tok/s | Primed tok/s | Primed TTFT (ms) | Primed TPOT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 557.21 | 558.72 | 28.25 | 1.763 |
| 4 | 40 | 2,108.48 | 2,111.55 | 68.26 | 1.828 |
| 16 | 160 | 6,191.86 | 6,181.65 | 135.83 | 2.452 |
| 24 | 120 | 7,974.50 | 7,997.88 | 170.28 | 2.827 |
| 32 | 160 | 9,231.19 | 9,248.19 | 187.86 | 3.266 |
| 48 | 240 | 11,068.85 | 11,045.38 | 231.95 | 4.102 |
| 64 | 320 | 12,183.00 | 12,187.69 | 277.25 | 4.955 |

The 320-token cache alignment allowed 960 tokens of reuse per request.
All 2,100 primed requests reported 960 cached tokens. In cold-start
runs, 2,072 of 2,100 requests reported 960. The remaining 28
requests reported zero. Per-request cached-token counts agreed with the
server metric deltas at every point. A hit leaves 2,040 input tokens to process.

At C64, independent random prompts with caching still enabled produced
10,467.61 tok/s, 333.72 ms mean TTFT and 5.754 ms mean TPOT.
The primed shared prefix increased output throughput by 16.43% in that comparison.
All 4,840 scored requests succeeded with zero preemptions. The hybrid greedy
head returned token IDs in all 211,739 scored sampling steps. Raw requests,
prompt hashes, server settings and per-round results are in
`/data/lxy/qwen034-shared1k-phAmEQ/`.

## Preparing GDN checkpoints before the forward pass

The FlashInfer GDN metadata builder now prepares the checkpoint export once
for a batch with an internal prefill checkpoint. It computes the end of each
convolution window in the original input, selects the corresponding row of
FlashInfer's recurrent states and sizes the export grid. A single transfer
carries those source indices and FlashInfer's cumulative checkpoint counts.
The plan owns an FP32 scratch buffer sized for the states this batch emits.

Each GDN layer submits a write on the model stream immediately after
FlashInfer produces that layer's states. The write uses the current cache
group's destination pages. Stream ordering lets the next layer reuse the
scratch. Batches in flight have separate plans. Pure decode skips this path.

We compared against `027a069ad5` on the same RTX 5090 with Qwen3.5-2B
MXFP8, TP1, BF16 SSM, prefix caching, MRV2, greedy K128 hybrid head and
MTP disabled. Across 64 shape-matched random-input mixed steps, thread CPU
time for the 18 export calls fell from 0.969 to 0.609 ms per step. Preparing
the new plan took 0.053 ms once per step. Inclusive FlashInfer GDN prefill
time across the layers fell from 6.324 to 5.757 ms and inclusive
`execute_model` CPU time from 17.958 to 17.761 ms. These timers are nested.

The table gives the elapsed interval between successive GPU-stream completion
events, including idle time. Two fixed cohorts matched on all step shapes
and graph modes. The pure-prefill measurement used 192 requests of 3,000
input tokens and one output token per round. The mixed and pure-decode
measurements used 64 requests of 3,000 input and 1,000 output tokens.

| Step | Steps per version | Baseline (ms) | Prepared (ms) |
| --- | ---: | ---: | ---: |
| One prefill row | 384 | 17.252 | 17.223 |
| Two prefill rows | 192 | 17.711 | 17.704 |
| Prefill with decode | 208 | 20.332 | 20.178 |
| Decode only | 1,998 | 4.078 | 4.078 |

The serving runs used concurrency 64, 320 scored requests per round and two
rounds per workload per version. Both versions used the same 3,000-token
inputs and generated 1,000 tokens per request with zero preemptions. The
shared-prefix run primed the 1,000-token prefix before timing. Every scored
request reused 960 tokens. Throughput is total output tokens divided by
total elapsed time across rounds. Step timers and CUPTI were disabled.

| Prompt | Baseline (output tok/s) | Prepared (output tok/s) | Change | Mean TTFT, baseline → prepared (ms) |
| --- | ---: | ---: | ---: | ---: |
| Random, zero hits | 10,480.02 | 10,525.01 | +0.43% | 344.4 → 335.2 |
| Shared 1,000 tokens | 12,150.61 | 12,258.21 | +0.89% | 287.9 → 271.3 |

All 36 greedy output sequences in the checkpoint regression workload matched
the baseline token for token under the corresponding cache condition. Sixteen
of those requests reused 2,880 tokens after a mixed batch. Both versions
showed a cold-versus-repeat difference for the same 321-token boundary case
and for one of eight batched 3,000-token prompts.

CUPTI traces on the same GPU used the preceding study's baseline and
matched each mixed step by scheduled shape and prompt hash. Across 208
random-input mixed steps, mean GPU idle time fell from 6.451 to 5.462 ms,
including a drop from 5.302 to 4.507 ms spent idle before submission.
Across 146 shared-prefix mixed steps, GPU idle time fell from 6.506 to
5.998 ms and idle before submission from 5.383 to 5.035 ms. Active GPU
time averaged 17.523 → 17.297 ms and 17.374 → 17.149 ms respectively.
The checkpoint write kernels themselves took 0.029 → 0.026 ms per random
mixed step and 0.032 → 0.028 ms per shared-prefix mixed step. Profiling
increases submission gaps, so the separate serving runs above quantify
the throughput effect.

Launch commands, traces, request hashes and `prepared-summary.json` are
in `/data/lxy/qwen034-prepared-checkpoints-xpI35T/`.

## Skipping redundant indexed GDN state initialization

For non-speculative FlashInfer GDN prefills, the metadata builder can prove
from exact CPU prefill lengths that every prefill row already has recurrent
state. On the indexed BF16 state-pool path, those batches skip the per-layer
kernel that would otherwise check the GPU mask and write no values. Cold or
mixed-initialization batches keep the existing kernel. During CUDA Graph
capture the kernel is always retained, so replay reads the current GPU mask.

On one RTX 5090, Qwen3.5-2B MXFP8 served 3,000-token prompts and exactly
1,000 output tokens at concurrency 64, with TP1, BF16 SSM, FlashInfer,
prefix caching, a 2,048-token prefill budget and the greedy K128 hybrid head.
Each condition ran two rounds of 320 requests, reversing both the input and
implementation order. The shared-prefix condition primed 1,000 tokens and
reused 960 per request; random prompts had no hits. There were no preemptions.

The control and optimized runs used one server. A worker probe switched the
GDN metadata builder and prefill function between the original methods from
`f2d667a4c0` and the modified methods. Both paths carried the same probe
wrapper. Throughput pools completion tokens over the two elapsed durations.

| Workload | Original output tok/s | Optimized output tok/s | Change | Mean TTFT, original → optimized (ms) |
| --- | ---: | ---: | ---: | ---: |
| Random, no hits | 10,677.12 | 10,718.91 | +0.39% | 319.87 → 316.14 |
| Shared prefix, 960-token hits | 12,402.14 | 12,518.17 | +0.94% | 264.75 → 259.35 |

All 640 shared-prefix response texts matched their paired control. For random
inputs, 639 of 640 matched. Repeating the differing random batch produced both
observed texts with either implementation: the baseline and optimized
versions exchanged which text they produced. In serial tests, that prompt
and two other prompts with batch-level differences produced identical token
IDs across implementations for cold, repeated and sibling requests.
Diagnostic runs checked 990 eligible batch metadata instances against the
live GPU mask and found no disagreement. A CUDA Graph replay test also changed
the mask after capture and verified that the required state was zeroed.

The benchmark scripts, per-request hashes, mask checks and test log are in
`/data/luyufan/serving_benchmark/results/gdn_zero_skip_20261119_x9n0Tp/`.
