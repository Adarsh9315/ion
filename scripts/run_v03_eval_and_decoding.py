"""Phase 11 Tasks 1 & 2: Independent hidden evaluation + 6-regime decoding benchmark on v0.2."""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.evolve import build_task_suite, canonical_failure_bucket, execute_in_sandbox, reconstruct_candidate
from ion.evolve.eval import (
    evaluate_hidden_independent,
    generate_completions_batch,
    verify_no_eval_leakage_in_files,
)
from ion.evolve.feedback import format_task_prompt
from ion.inference import GenerationConfig, IONGenerator


BASE_PROMPTS = [
    "Thermodynamics is the branch of physics that studies",
    "In linear algebra, the eigenvalues and eigenvectors of a matrix",
    "During the nineteenth century, advances in chemistry led to",
    "Probability theory provides a mathematical framework for",
    "La physique quantique décrit le comportement de",
    "Die Mathematik beschäftigt sich mit abstrakten Strukturen",
    "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n",
    "def parse_records(lines: list[str]) -> dict[str, int]:\n    \"\"\"Parse key=value lines into a dictionary.\"\"\"\n",
    "class Stack:\n    \"\"\"Simple LIFO stack implementation.\"\"\"\n    def __init__(self) -> None:\n",
    "def binary_search(nums: list[int], target: int) -> int:\n    \"\"\"Return index of target or -1.\"\"\"\n",
    "Algorithmic complexity measures the number of operations required",
    "Artificial neural networks learn layered representations from",
]


def _text_metrics(token_lists: list[list[int]]) -> dict[str, float]:
    rep4_vals: list[float] = []
    d2_vals: list[float] = []
    lens: list[int] = []
    for ids in token_lists:
        lens.append(len(ids))
        if len(ids) >= 4:
            g4 = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
            rep4_vals.append(1.0 - len(set(g4)) / len(g4))
        else:
            rep4_vals.append(0.0)
        if len(ids) >= 2:
            g2 = [tuple(ids[i : i + 2]) for i in range(len(ids) - 1)]
            d2_vals.append(len(set(g2)) / len(g2))
        else:
            d2_vals.append(1.0)
    return {
        "mean_completion_tokens": round(sum(lens) / max(1, len(lens)), 2),
        "mean_rep_4gram": round(sum(rep4_vals) / max(1, len(rep4_vals)), 4),
        "mean_distinct_2": round(sum(d2_vals) / max(1, len(d2_vals)), 4),
    }


def _output_diversity(grouped_texts: list[list[str]]) -> float:
    """Unique outputs fraction across repeated draws per prompt."""
    ratios = [len(set(group)) / max(1, len(group)) for group in grouped_texts]
    return round(sum(ratios) / max(1, len(ratios)), 4)


def run_decoding_benchmark(
    base_ckpt: Path,
    warmup_ckpt: Path,
    tok_path: Path,
    eval_tasks: list[Any],
    seed: int = 42,
) -> dict[str, Any]:
    regimes: list[tuple[str, GenerationConfig]] = [
        ("1_greedy", GenerationConfig(max_new_tokens=96, do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=0)),
        ("2_temp_0.7", GenerationConfig(max_new_tokens=96, do_sample=True, temperature=0.7, top_k=0, top_p=1.0)),
        ("3_temp_0.8_top_p_0.9", GenerationConfig(max_new_tokens=96, do_sample=True, temperature=0.8, top_k=0, top_p=0.9)),
        ("4_temp_0.7_top_k_50", GenerationConfig(max_new_tokens=96, do_sample=True, temperature=0.7, top_k=50, top_p=1.0)),
        (
            "5_temp_0.7_top_p_0.9_rep_1.15",
            GenerationConfig(max_new_tokens=96, do_sample=True, temperature=0.7, top_k=0, top_p=0.9, repetition_penalty=1.15),
        ),
        (
            "6_combined_sampling_rep_controls",
            GenerationConfig(
                max_new_tokens=96,
                do_sample=True,
                temperature=0.7,
                top_k=50,
                top_p=0.9,
                repetition_penalty=1.15,
                no_repeat_ngram_size=4,
            ),
        ),
    ]

    gen_base = IONGenerator.from_checkpoint(base_ckpt, tok_path)
    gen_warm = IONGenerator.from_checkpoint(warmup_ckpt, tok_path)
    task_prompts = [format_task_prompt(t) for t in eval_tasks]

    results: list[dict[str, Any]] = []
    for name, cfg in regimes:
        print(f"  Benchmarking decoding regime: {name}", flush=True)
        # Workload A: Base model across 12 prose/code prompts x 3 draws for diversity
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        base_draws_prompts = [p for p in BASE_PROMPTS for _ in range(3)]
        base_texts, _, base_ms = generate_completions_batch(gen_base, base_draws_prompts, cfg, batch_size=12)
        base_token_lists = [gen_base.tokenizer.encode(t, add_bos=False, add_eos=False) for t in base_texts]
        base_metrics = _text_metrics(base_token_lists)
        grouped = [base_texts[i * 3 : (i + 1) * 3] for i in range(len(BASE_PROMPTS))]
        base_metrics["output_diversity_unique_ratio"] = _output_diversity(grouped)
        base_metrics["latency_ms_per_prompt"] = round(base_ms / len(base_draws_prompts), 2)

        # Syntax validity on the 4 Python prompts (indices 6..9 -> draws 18..29)
        code_draws = base_texts[18:30]
        code_prompt_prefixes = [p for p in BASE_PROMPTS[6:10] for _ in range(3)]
        base_code_syntax_ok = 0
        for pref, comp in zip(code_prompt_prefixes, code_draws):
            try:
                ast.parse(pref + comp)
                base_code_syntax_ok += 1
            except SyntaxError:
                pass
        base_metrics["base_code_syntax_valid_rate"] = round(base_code_syntax_ok / len(code_draws), 4)

        # Workload B: Warmup model across all 42 hidden_eval tasks
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        code_texts, _, code_ms = generate_completions_batch(gen_warm, task_prompts, cfg, batch_size=16)
        code_tok_lists = [gen_warm.tokenizer.encode(t, add_bos=False, add_eos=False) for t in code_texts]
        code_text_stats = _text_metrics(code_tok_lists)

        syntax_valid = 0
        exec_pass = 0
        bucket_counts: Counter[str] = Counter()
        for task, raw in zip(eval_tasks, code_texts):
            cand = reconstruct_candidate(task, raw)
            res = execute_in_sandbox(cand, task.entry_point, task.test_cases)
            if res.syntax_valid:
                syntax_valid += 1
            if res.passed:
                exec_pass += 1
            bucket_counts[canonical_failure_bucket(cand, res)] += 1

        results.append(
            {
                "regime": name,
                "config": cfg.__dict__,
                "base_prose_and_code": base_metrics,
                "hidden_eval_code": {
                    **code_text_stats,
                    "syntax_valid_rate": round(syntax_valid / len(eval_tasks), 4),
                    "executable_pass_rate": round(exec_pass / len(eval_tasks), 4),
                    "passed_count": exec_pass,
                    "total_tasks": len(eval_tasks),
                    "failure_buckets": dict(bucket_counts),
                    "latency_ms_per_task": round(code_ms / len(eval_tasks), 2),
                },
                "sample_prose": base_texts[0][:160],
                "sample_code": (BASE_PROMPTS[6] + base_texts[18])[:200],
            }
        )

    return {"seed": seed, "base_prompts": len(BASE_PROMPTS), "hidden_eval_tasks": len(eval_tasks), "regimes": results}


def main() -> int:
    splits = build_task_suite(verify_references=False)
    train_tasks = splits["train_warmup"] + splits["train_evolve"]
    eval_tasks = splits["hidden_eval"]

    v02_corpus_files = [
        ROOT / "datasets" / "processed" / "ion_v02_50m" / "train.jsonl",
        ROOT / "datasets" / "processed" / "ion_v02_50m" / "val.jsonl",
    ]
    leak_check = verify_no_eval_leakage_in_files(train_tasks, eval_tasks, corpus_jsonl_paths=v02_corpus_files)
    print("Leakage verification:", json.dumps(leak_check), flush=True)

    base_ckpt = ROOT / "checkpoints" / "ion_base_v02" / "seed42" / "best.pt"
    warm_ckpt = ROOT / "checkpoints" / "ion_base_v02" / "readiness_warmup" / "final.pt"
    tok_path = ROOT / "checkpoints" / "ion_base_v02" / "tokenizer.json"

    print("\n=== Task 1: Independent Hidden Evaluation (42 tasks) — v0.2 Base ===", flush=True)
    eval_base = evaluate_hidden_independent(
        base_ckpt,
        tok_path,
        eval_tasks,
        max_new_tokens=112,
        pass3_num_samples=3,
        seed=42,
        output_json_path=ROOT / "experiments" / "eval_v03_v02_base.json",
    )
    print("v0.2 Base metrics:", json.dumps(eval_base["metrics"]), flush=True)

    print("\n=== Task 1: Independent Hidden Evaluation (42 tasks) — v0.2 + Stage-0 Warmup ===", flush=True)
    eval_warm = evaluate_hidden_independent(
        warm_ckpt,
        tok_path,
        eval_tasks,
        max_new_tokens=112,
        pass3_num_samples=3,
        seed=42,
        output_json_path=ROOT / "experiments" / "eval_v03_v02_warmup.json",
    )
    print("v0.2 Warmup metrics:", json.dumps(eval_warm["metrics"]), flush=True)
    print("v0.2 Warmup by_category:", json.dumps(eval_warm["by_category"]), flush=True)
    print("v0.2 Warmup failure_classification:", json.dumps(eval_warm["failure_classification"]), flush=True)

    print("\n=== Task 2: 6-Regime Decoding Benchmark ===", flush=True)
    dec_bench = run_decoding_benchmark(base_ckpt, warm_ckpt, tok_path, eval_tasks, seed=42)
    dec_out = ROOT / "experiments" / "decoding_benchmark_v02.json"
    dec_out.write_text(json.dumps(dec_bench, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in dec_bench["regimes"]:
        print(
            f"  {r['regime']}: base_rep4={r['base_prose_and_code']['mean_rep_4gram']} "
            f"d2={r['base_prose_and_code']['mean_distinct_2']} div={r['base_prose_and_code']['output_diversity_unique_ratio']} "
            f"| eval_syntax={r['hidden_eval_code']['syntax_valid_rate']} eval_pass={r['hidden_eval_code']['executable_pass_rate']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
