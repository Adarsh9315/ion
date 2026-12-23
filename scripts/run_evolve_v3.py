"""Phase 11 Task 5: ION Evolve v3 controlled runner with structured stateful/debugging curriculum,
difficulty-based sampling, execution feedback, and per-category evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.data.corpus_v03 import build_stateful_and_reasoning_programming_docs, sanitize_against_eval_tasks
from ion.evolve import build_task_suite, split_signature_and_body
from ion.evolve.eval import (
    evaluate_hidden_independent,
    summarize_multi_seed,
    verify_no_eval_leakage_in_files,
)
from ion.evolve.feedback import format_feedback_prompt, format_task_prompt
from ion.evolve.trainer_seq import EncodedExample, encode_prompt_completion, train_sequence_experiment
from ion.inference import GenerationConfig
from ion.tokenizer import BPETokenizer
from ion.training import TrainConfig, load_checkpoint
from scripts.run_evolve_v2 import (
    _collect_rollouts,
    _cooldown_if_warm,
    _encode_sft_list,
    _eval_failure_recovery,
    _save_jsonl,
)


def _encode_structured_stateful_examples(
    tokenizer: BPETokenizer,
    eval_tasks: list[Any],
    max_seq_len: int,
) -> list[EncodedExample]:
    """Build structured multi-step / stateful / repair instruction examples disjoint from hidden_eval."""
    raw_docs = build_stateful_and_reasoning_programming_docs()
    clean_docs, _ = sanitize_against_eval_tasks(raw_docs, eval_tasks)
    examples: list[EncodedExample] = []
    for doc in clean_docs:
        marker = "```python\n"
        if marker not in doc.text:
            continue
        prompt_part, code_rest = doc.text.split(marker, 1)
        code_body = code_rest.split("```", 1)[0].strip()
        if not prompt_part.strip() or not code_body:
            continue
        diff = 3 if doc.domain in ("code_repair", "debugging", "algorithms") else 2
        examples.append(
            encode_prompt_completion(
                tokenizer,
                f"{prompt_part.strip()}\n```python\n",
                f"{code_body}\n```\n<|end|>",
                max_seq_len=max_seq_len,
                difficulty=diff,
                meta={"doc_id": doc.doc_id, "domain": doc.domain, "kind": "structured_stateful_v03"},
            )
        )
    return examples


def _aggregate_nested(seed_runs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for run in seed_runs:
        sub = run["eval"].get(key, {})
        for name, stats in sub.items():
            buckets[str(name)]["greedy_pass_at_1"].append(float(stats["greedy_pass_at_1"]))
            buckets[str(name)]["sampled_pass_at_1"].append(float(stats["sampled_pass_at_1"]))
            buckets[str(name)]["pass_at_3"].append(float(stats["pass_at_3"]))
    out: dict[str, Any] = {}
    for name, metrics in sorted(buckets.items()):
        out[name] = {
            m: summarize_multi_seed(vals)
            for m, vals in metrics.items()
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 11 Task 5 ION Evolve v3 experiments")
    parser.add_argument("--base-ckpt", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "seed42" / "best.pt"))
    parser.add_argument("--tok", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "tokenizer.json"))
    parser.add_argument("--tag", type=str, default="v3_on_v03_100m")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--warmup-steps", type=int, default=75)
    parser.add_argument("--exp-steps", type=int, default=140)
    parser.add_argument("--max-new-tokens", type=int, default=112)
    parser.add_argument(
        "--corpus-jsonl",
        type=str,
        nargs="*",
        default=[
            str(ROOT / "datasets" / "processed" / "ion_v03_100m" / "train.jsonl"),
            str(ROOT / "datasets" / "processed" / "ion_v03_100m" / "val.jsonl"),
        ],
    )
    args = parser.parse_args()

    base_ckpt = Path(args.base_ckpt)
    tok_path = Path(args.tok)
    tokenizer = BPETokenizer.load(tok_path)

    data_dir = ROOT / "datasets" / f"evolve_{args.tag}"
    cat_dir = data_dir / "by_category"
    ckpt_root = ROOT / "checkpoints" / f"evolve_{args.tag}"
    log_root = ROOT / "logs" / f"evolve_{args.tag}"

    splits = build_task_suite(verify_references=True)
    warmup_tasks = splits["train_warmup"]
    evolve_tasks = splits["train_evolve"]
    eval_tasks = splits["hidden_eval"]

    corpus_paths = [Path(p) for p in args.corpus_jsonl if Path(p).exists()]
    leak_report = verify_no_eval_leakage_in_files(warmup_tasks + evolve_tasks, eval_tasks, corpus_jsonl_paths=corpus_paths)
    print(f"=== ION Evolve v3 ({args.tag}) Split & Leakage Verification ===", flush=True)
    print(json.dumps(leak_report), flush=True)

    _save_jsonl(data_dir / "train_warmup.jsonl", [t.to_dict() for t in warmup_tasks])
    _save_jsonl(data_dir / "train_evolve.jsonl", [t.to_dict() for t in evolve_tasks])
    _save_jsonl(data_dir / "hidden_eval.jsonl", [t.to_dict() for t in eval_tasks])

    # Export separate category-level training datasets (no hidden_eval)
    by_cat_train: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in evolve_tasks:
        by_cat_train[t.category].append(t.to_dict())
    for cat, rows in sorted(by_cat_train.items()):
        _save_jsonl(cat_dir / f"{cat}_train.jsonl", rows)

    sample_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=0.7,
        top_k=0,
        top_p=0.9,
        repetition_penalty=1.0,
        do_sample=True,
        stop_on_eos=True,
    )

    base_eval = evaluate_hidden_independent(
        base_ckpt, tok_path, eval_tasks, sample_config=sample_cfg, max_new_tokens=args.max_new_tokens, seed=42
    )
    print(f"Base model hidden_eval: {base_eval['metrics']}", flush=True)

    # Shared Stage-0 Warmup
    print(f"\n=== Shared Stage-0 Warmup ({len(warmup_tasks)} tasks, {args.warmup_steps} steps) ===", flush=True)
    warmup_model, _ = load_checkpoint(base_ckpt, device="cpu")
    ctx_len = warmup_model.config.context_length
    warmup_examples = _encode_sft_list(warmup_tasks, tokenizer, max_seq_len=ctx_len)
    warmup_dir = ckpt_root / "shared_warmup"
    warmup_train = train_sequence_experiment(
        warmup_model,
        tokenizer,
        warmup_examples,
        TrainConfig(
            seed=42,
            micro_batch_size=8,
            gradient_accumulation_steps=2,
            max_steps=args.warmup_steps,
            learning_rate=4.0e-4,
            min_learning_rate=1.0e-4,
            warmup_steps=max(5, args.warmup_steps // 10),
            weight_decay=0.05,
            grad_clip=1.0,
            log_interval=25,
            max_vram_gb=7.5,
        ),
        checkpoint_dir=warmup_dir,
        log_path=log_root / "shared_warmup.jsonl",
        verbose=True,
    )
    warmup_ckpt = warmup_dir / "final.pt"
    warmup_eval = evaluate_hidden_independent(
        warmup_ckpt, tok_path, eval_tasks, sample_config=sample_cfg, max_new_tokens=args.max_new_tokens, seed=42
    )
    print(f"Warmup hidden_eval: {warmup_eval['metrics']}", flush=True)

    # Execution-grounded rollouts on train_evolve
    print(f"\n=== Collecting Rollouts on {len(evolve_tasks)} Evolve Tasks ===", flush=True)
    rollouts = _collect_rollouts(warmup_ckpt, tok_path, evolve_tasks, num_samples=5, max_new_tokens=args.max_new_tokens, seed=42)
    _save_jsonl(data_dir / "rollouts.jsonl", [r.to_dict() for r in rollouts])

    passing_records = [r for r in rollouts if r.execution_result["passed"]]
    failing_records = [r for r in rollouts if not r.execution_result["passed"]]
    fail_cats = Counter(r.failure_category for r in failing_records)
    print(
        f"Rollouts: total={len(rollouts)} | passed={len(passing_records)} "
        f"({len({r.task_id for r in passing_records})}/{len(evolve_tasks)} tasks) | "
        f"failed={len(failing_records)} | cats={dict(fail_cats)}",
        flush=True,
    )

    task_by_id = {t.task_id: t for t in evolve_tasks}
    examples_A_B = _encode_sft_list(evolve_tasks, tokenizer, max_seq_len=ctx_len)

    seen_pass: set[tuple[str, str]] = set()
    examples_C: list[EncodedExample] = []
    for r in passing_records:
        key = (r.task_id, r.model_generated_attempt)
        if key in seen_pass:
            continue
        seen_pass.add(key)
        t = task_by_id[r.task_id]
        _, body = split_signature_and_body(r.model_generated_attempt)
        examples_C.append(
            encode_prompt_completion(
                tokenizer,
                format_task_prompt(t),
                f"{body}\n<|end|>",
                max_seq_len=ctx_len,
                difficulty=t.difficulty,
                meta={"task_id": t.task_id, "kind": "verified_success"},
            )
        )

    seen_fail: set[tuple[str, str]] = set()
    examples_D_fail: list[EncodedExample] = []
    for r in failing_records:
        key = (r.task_id, r.model_generated_attempt)
        if key in seen_fail:
            continue
        seen_fail.add(key)
        t = task_by_id[r.task_id]
        _, corr_body = split_signature_and_body(r.corrected_solution)
        examples_D_fail.append(
            encode_prompt_completion(
                tokenizer,
                format_feedback_prompt(r),
                f"{corr_body}\n<|end|>",
                max_seq_len=ctx_len,
                difficulty=t.difficulty,
                meta={"task_id": t.task_id, "kind": "failure_correction", "failure_category": r.failure_category},
            )
        )

    if examples_C and examples_D_fail:
        rep = max(1, len(examples_D_fail) // len(examples_C))
        examples_D = (examples_C * rep) + examples_D_fail
    else:
        examples_D = list(examples_C) + examples_D_fail

    structured_examples = _encode_structured_stateful_examples(tokenizer, eval_tasks, max_seq_len=ctx_len)
    # Condition E combines structured stateful/multi-step/debugging instructions + execution feedback + verified SFT under difficulty curriculum
    examples_E = list(examples_A_B) + list(examples_D) + (structured_examples * 2)

    conditions: list[tuple[str, list[EncodedExample], bool]] = [
        ("A_standard_sft", examples_A_B, False),
        ("B_curriculum", examples_A_B, True),
        ("C_success_only", examples_C, False),
        ("D_ion_evolve", examples_D, False),
        ("E_evolve_v3_curriculum", examples_E, True),
    ]

    results_by_cond: dict[str, Any] = {}
    for cond_name, cond_examples, use_curr in conditions:
        if not cond_examples:
            results_by_cond[cond_name] = {"skipped": True, "reason": "0 examples"}
            continue
        seed_runs: list[dict[str, Any]] = []
        for seed in args.seeds:
            _cooldown_if_warm(threshold_c=82, pause_sec=3.0)
            print(
                f"\n--- {cond_name} (seed={seed}, examples={len(cond_examples)}, curriculum={use_curr}, steps={args.exp_steps}) ---",
                flush=True,
            )
            m, _ = load_checkpoint(warmup_ckpt, device="cpu")
            tcfg = TrainConfig(
                seed=seed,
                micro_batch_size=8,
                gradient_accumulation_steps=2,
                max_steps=args.exp_steps,
                learning_rate=3.0e-4,
                min_learning_rate=5.0e-5,
                warmup_steps=max(5, args.exp_steps // 10),
                weight_decay=0.05,
                grad_clip=1.0,
                log_interval=max(10, args.exp_steps // 5),
                max_vram_gb=7.5,
            )
            run_ckpt_dir = ckpt_root / f"{cond_name}_seed{seed}"
            run_log = log_root / f"{cond_name}_seed{seed}.jsonl"
            train_res = train_sequence_experiment(
                m, tokenizer, cond_examples, tcfg, checkpoint_dir=run_ckpt_dir, log_path=run_log, curriculum=use_curr, verbose=True
            )
            indep_eval = evaluate_hidden_independent(
                run_ckpt_dir / "final.pt",
                tok_path,
                eval_tasks,
                sample_config=sample_cfg,
                max_new_tokens=args.max_new_tokens,
                pass3_num_samples=3,
                seed=seed,
            )
            rec_eval = _eval_failure_recovery(
                run_ckpt_dir / "final.pt", tok_path, eval_tasks, indep_eval, max_new_tokens=args.max_new_tokens
            )
            print(f"  Eval {cond_name} seed={seed}: {indep_eval['metrics']} | recovery={rec_eval}", flush=True)
            seed_runs.append({"seed": seed, "train": train_res, "eval": indep_eval, "recovery": rec_eval})

        results_by_cond[cond_name] = {
            "num_unique_examples": len(cond_examples),
            "curriculum": use_curr,
            "seeds": seed_runs,
            "aggregate": {
                "greedy_pass_at_1": summarize_multi_seed([r["eval"]["metrics"]["greedy_pass_at_1"] for r in seed_runs]),
                "sampled_pass_at_1": summarize_multi_seed([r["eval"]["metrics"]["independent_sampled_pass_at_1"] for r in seed_runs]),
                "pass_at_3": summarize_multi_seed([r["eval"]["metrics"]["independent_pass_at_3"] for r in seed_runs]),
                "failure_recovery_rate": summarize_multi_seed(
                    [r["recovery"]["rate"] for r in seed_runs if r["recovery"]["rate"] is not None]
                ),
                "train_tokens": summarize_multi_seed([float(r["train"]["total_tokens"]) for r in seed_runs]),
                "train_elapsed_sec": summarize_multi_seed([float(r["train"]["elapsed_sec"]) for r in seed_runs]),
                "peak_vram_mb": summarize_multi_seed([float(r["train"]["peak_vram_mb"]) for r in seed_runs]),
            },
            "by_category_aggregate": _aggregate_nested(seed_runs, "by_category"),
            "by_difficulty_aggregate": _aggregate_nested(seed_runs, "by_difficulty"),
        }

    out_report = {
        "tag": args.tag,
        "base_checkpoint": str(base_ckpt),
        "tokenizer": str(tok_path),
        "seeds": args.seeds,
        "warmup_steps": args.warmup_steps,
        "exp_steps": args.exp_steps,
        "max_new_tokens": args.max_new_tokens,
        "category_train_counts": {k: len(v) for k, v in sorted(by_cat_train.items())},
        "structured_stateful_examples": len(structured_examples),
        "leakage_verification": leak_report,
        "rollout_summary": {
            "total_rollouts": len(rollouts),
            "passed_rollouts": len(passing_records),
            "unique_passed_tasks": len({r.task_id for r in passing_records}),
            "failed_rollouts": len(failing_records),
            "failure_categories": dict(fail_cats),
            "examples_A_B": len(examples_A_B),
            "examples_C_success_only": len(examples_C),
            "examples_D_fail_unique": len(examples_D_fail),
            "examples_D_total": len(examples_D),
            "examples_E_total": len(examples_E),
        },
        "base_eval": base_eval,
        "shared_warmup": {"train": warmup_train, "eval": warmup_eval},
        "conditions": results_by_cond,
    }
    out_path = ROOT / "experiments" / f"evolve_{args.tag}_results.json"
    out_path.write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
