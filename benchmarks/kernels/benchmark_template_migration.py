# SPDX-License-Identifier: Apache-2.0
"""Compare prefill and decode across template migrations using identical requests."""

import argparse
import importlib.metadata
import json
import os
import random
import subprocess
import time
from pathlib import Path

from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    config = dict(
        model=args.model,
        tensor_parallel_size=1,
        max_model_len=8192,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.8,
        attention_backend="FLASHINFER",
        mamba_ssm_cache_dtype="bfloat16",
        kv_cache_dtype="auto",
        language_model_only=True,
        enable_prefix_caching=False,
        cudagraph_capture_sizes=[1, 2, 4, 8, 16, 24, 32, 48, 64],
        disable_log_stats=False,
        seed=1729,
    )
    record = dict(
        config=config,
        rows=[],
        precision=[],
        git_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        versions={
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "triton",
                "flashinfer-python",
                "mxfp6-sm120",
                "transformers",
                "numpy",
            )
        },
        environment={
            k: v
            for k, v in os.environ.items()
            if k.startswith(("VLLM_", "CUDA_VISIBLE", "FLASHINFER_"))
        },
        timing_scope=(
            "offline engine; TTFT includes queue and chunked prefill; "
            "decode excludes first token"
        ),
    )

    def save():
        args.output.write_text(json.dumps(record, indent=2, ensure_ascii=False))

    llm = LLM(**config)
    rng = random.Random(1729)
    tokens = [[rng.randrange(1000, 20000) for _ in range(4096)] for _ in range(32)]
    for kind, isl, osl in [
        ("prefill", 2048, 1),
        ("prefill", 4096, 1),
        ("decode", 3000, 256),
    ]:
        for bs in (1, 16, 32):
            prompts = [{"prompt_token_ids": t[:isl]} for t in tokens[:bs]]
            params = SamplingParams(temperature=0, max_tokens=osl, ignore_eos=True)
            llm.generate(prompts, params, use_tqdm=False)
            for repeat in range(args.repeats):
                start = time.perf_counter()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                elapsed = time.perf_counter() - start
                assert len(outputs) == bs
                assert all(len(r.outputs[0].token_ids) == osl for r in outputs)
                row = dict(
                    kind=kind,
                    isl=isl,
                    osl=osl,
                    bs=bs,
                    repeat=repeat,
                    wall_seconds=elapsed,
                    input_tps=bs * isl / elapsed,
                    output_tps=bs * osl / elapsed,
                )
                metrics = [r.metrics for r in outputs]
                if all(m is not None for m in metrics):
                    row["ttft_ms"] = [m.first_token_latency * 1000 for m in metrics]
                    if osl > 1:
                        row["tpot_ms"] = [
                            (m.last_token_ts - m.first_token_ts) * 1000 / (osl - 1)
                            for m in metrics
                        ]
                        row["decode_tps"] = (
                            bs
                            * (osl - 1)
                            / (
                                max(m.last_token_ts for m in metrics)
                                - min(m.first_token_ts for m in metrics)
                            )
                        )
                record["rows"].append(row)
                save()
                print(json.dumps(row), flush=True)
    from vllm.sampling_params import RequestOutputKind

    record["pure_decode"] = []
    for bs in (1, 16, 32):
        for repeat in range(args.repeats):
            counts = {f"pure-{bs}-{repeat}-{i}": 0 for i in range(bs)}
            params = SamplingParams(
                temperature=0,
                max_tokens=256,
                ignore_eos=True,
                output_kind=RequestOutputKind.DELTA,
            )
            for i, req_id in enumerate(counts):
                llm.llm_engine.add_request(
                    req_id, {"prompt_token_ids": tokens[i][:3000]}, params
                )
            finished = set()
            durations = []
            step_tokens = []
            while llm.llm_engine.has_unfinished_requests():
                pure = all(counts.values()) and not finished
                start = time.perf_counter()
                outputs = llm.llm_engine.step()
                duration = time.perf_counter() - start
                emitted = 0
                for output in outputs:
                    n = len(output.outputs[0].token_ids)
                    counts[output.request_id] += n
                    emitted += n
                    if output.finished:
                        finished.add(output.request_id)
                if pure and emitted:
                    durations.append(duration)
                    step_tokens.append(emitted)
            assert all(n == 256 for n in counts.values()), counts
            assert len(durations) > 100
            record["pure_decode"].append(
                dict(
                    bs=bs,
                    repeat=repeat,
                    input_len=3000,
                    output_len=256,
                    steps=len(durations),
                    step_seconds=durations,
                    step_tokens=step_tokens,
                    tokens_per_second=sum(step_tokens) / sum(durations),
                    milliseconds_per_step=1000 * sum(durations) / len(durations),
                )
            )
            save()
    tokenizer = llm.get_tokenizer()
    texts = [
        "The capital of France is Paris. Paris is known for its museums.",
        "水在标准大气压下的沸点是一百摄氏度。温度变化会影响物质的状态。",
        "A compiler translates source code into instructions for a computer.",
        "Calculate 17 plus 25. The result is 42, because 17 + 25 = 42.",
    ]
    fixed = [{"prompt_token_ids": tokenizer.encode(texts[i % 4])} for i in range(32)]
    for bs in (1, 16, 32):
        for repeat in range(2):
            outputs = llm.generate(
                fixed[:bs],
                SamplingParams(
                    temperature=0, max_tokens=16, prompt_logprobs=1, logprobs=1
                ),
                use_tqdm=False,
            )
            record["precision"].append(
                dict(
                    bs=bs,
                    repeat=repeat,
                    requests=[
                        dict(
                            prompt_ids=r.prompt_token_ids,
                            output_ids=list(r.outputs[0].token_ids),
                            gold_logprobs=[
                                entry[token].logprob
                                for token, entry in zip(
                                    r.prompt_token_ids[1:], r.prompt_logprobs[1:]
                                )
                            ],
                        )
                        for r in outputs
                    ],
                )
            )
            save()
    from tests.evals.gsm8k.gsm8k_eval import _build_gsm8k_prompts, get_answer_value

    eval_prompts, labels = _build_gsm8k_prompts(num_questions=64, num_shots=5)
    outputs = llm.generate(
        eval_prompts,
        SamplingParams(temperature=0, max_tokens=1024, stop=["\nQuestion:"]),
        use_tqdm=False,
    )
    answers = [get_answer_value(r.outputs[0].text) for r in outputs]
    record["gsm8k"] = dict(
        questions=64,
        shots=5,
        max_tokens=1024,
        accuracy=sum(a == b for a, b in zip(answers, labels)) / len(labels),
        labels=labels,
        answers=answers,
        texts=[r.outputs[0].text for r in outputs],
        output_lengths=[len(r.outputs[0].token_ids) for r in outputs],
        finish_reasons=[r.outputs[0].finish_reason for r in outputs],
    )
    save()
    record["receipt"] = llm.llm_engine.engine_core.collective_rpc(
        "mach_upstream_receipt"
    )
    save()
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
