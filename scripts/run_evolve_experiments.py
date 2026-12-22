"""Step 5 & 6: Controlled ION Evolve experiments (A: SFT, B: Curriculum, C: Success-Only, D: ION Evolve)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.evolve import (
    AttemptRecord,
    CodingTask,
    build_task_suite,
    evaluate_and_record_attempt,
    format_correction_example,
    format_sft_example,
    split_signature_and_body,
    verify_no_split_leakage,
)
from ion.evolve.eval import evaluate_model_on_tasks, generate_completions_batch, summarize_multi_seed
from ion.evolve.feedback import format_feedback_prompt, format_task_prompt
from ion.evolve.trainer_seq import EncodedExample, encode_prompt_completion, train_sequence_experiment
from ion.inference import GenerationConfig, IONGenerator
from ion.tokenizer import BPETokenizer
from ion.training import TrainConfig, load_checkpoint, query_gpu_stats


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _cooldown_if_warm(threshold_c: int = 80, pause_sec: float = 3.0) -> None:
    gpu = query_gpu_stats()
    if gpu.available and gpu.temperature_c is not None and gpu.temperature_c >= threshold_c:
        time.sleep(pause_sec)


def _encode_sft_list(tasks: list[CodingTask], tokenizer: BPETokenizer, max_seq_len: int) -> list[EncodedExample]:
    examples: list[EncodedExample] = []
    for t in tasks:
        prompt = format_task_prompt(t)
        _, body = split_signature_and_body(t.reference_solution)
        comp = f"{body}\n<|end|>"
        examples.append(
            encode_prompt_completion(
                tokenizer,
                prompt,
                comp,
                max_seq_len=max_seq_len,
                difficulty=t.difficulty,
                meta={"task_id": t.task_id, "kind": "reference_sft"},
            )
        )
    return examples


def _collect_rollouts(
    checkpoint_path: Path,
    tokenizer_path: Path,
    tasks: list[CodingTask],
    num_samples: int = 3,
    seed: int = 42,
) -> list[AttemptRecord]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    gen = IONGenerator.from_checkpoint(checkpoint_path, tokenizer_path)
    greedy_cfg = GenerationConfig(max_new_tokens=72, do_sample=False, stop_on_eos=True)
    sample_cfg = GenerationConfig(max_new_tokens=72, temperature=0.7, top_k=35, top_p=0.9, do_sample=True, stop_on_eos=True)

    prompts = [format_task_prompt(t) for t in tasks]
    greedy_texts, _, _ = generate_completions_batch(gen, prompts, greedy_cfg, batch_size=16)

    sample_prompts: list[str] = []
    for p in prompts:
        sample_prompts.extend([p] * num_samples)
    sample_texts, _, _ = generate_completions_batch(gen, sample_prompts, sample_cfg, batch_size=16)

    records: list[AttemptRecord] = []
    for idx, t in enumerate(tasks):
        records.append(evaluate_and_record_attempt(t, greedy_texts[idx]))
        base_s = idx * num_samples
        for s_off in range(num_samples):
            records.append(evaluate_and_record_attempt(t, sample_texts[base_s + s_off]))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ION Evolve controlled experiments")
    parser.add_argument("--pilot", action="store_true", help="Run fast pilot validation")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--exp-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    args = parser.parse_args()

    is_pilot = args.pilot
    seeds = args.seeds or ([42] if is_pilot else [42, 1337, 2026])
    warmup_steps = args.warmup_steps or (60 if is_pilot else 75)
    exp_steps = args.exp_steps or (60 if is_pilot else 140)

    base_ckpt = ROOT / "checkpoints" / "ion_base_v01" / "best.pt"
    tok_path = ROOT / "checkpoints" / "ion_base_v01" / "tokenizer.json"
    if not base_ckpt.exists() or not tok_path.exists():
        raise FileNotFoundError("ION v0.1 baseline checkpoint or tokenizer not found!")

    tokenizer = BPETokenizer.load(tok_path)
    tag = "pilot" if is_pilot else "exp01"
    data_dir = ROOT / "datasets" / f"evolve_{tag}"
    ckpt_root = ROOT / "checkpoints" / f"evolve_{tag}"
    log_root = ROOT / "logs" / f"evolve_{tag}"

    print(f"=== Step 5/6 ({'PILOT' if is_pilot else 'FULL EXPERIMENT'}): Task Verification ===")
    splits = build_task_suite(verify_references=True)
    warmup_tasks = splits["train_warmup"]
    evolve_tasks = splits["train_evolve"][:60] if is_pilot else splits["train_evolve"]
    eval_tasks = splits["hidden_eval"][:14] if is_pilot else splits["hidden_eval"]

    leak_report = verify_no_split_leakage(warmup_tasks + evolve_tasks, eval_tasks)
    print("Split verification:", json.dumps(leak_report))

    _save_jsonl(data_dir / "train_warmup.jsonl", [t.to_dict() for t in warmup_tasks])
    _save_jsonl(data_dir / "train_evolve.jsonl", [t.to_dict() for t in evolve_tasks])
    _save_jsonl(data_dir / "hidden_eval.jsonl", [t.to_dict() for t in eval_tasks])
    (data_dir / "split_verification.json").write_text(json.dumps(leak_report, indent=2), encoding="utf-8")

    # 1. Evaluate untouched ION v0.1 baseline on hidden_eval
    print("\n=== Evaluating Untouched ION v0.1 Baseline on Hidden Eval ===")
    base_eval = evaluate_model_on_tasks(
        base_ckpt, tok_path, eval_tasks, num_samples=3, max_new_tokens=72, eval_failure_recovery=True, seed=42
    )
    print(f"ION v0.1 Base: greedy_pass@1={base_eval['greedy_pass_at_1']}, pass@3={base_eval['pass_at_3']}, recovery={base_eval['failure_recovery_rate']}")

    # 2. Shared Stage-0 Warmup on train_warmup ONLY
    print(f"\n=== Shared Stage-0 Warmup ({len(warmup_tasks)} tasks, {warmup_steps} steps) ===")
    warmup_model, _ = load_checkpoint(base_ckpt, device="cpu")
    ctx_len = warmup_model.config.context_length
    warmup_examples = _encode_sft_list(warmup_tasks, tokenizer, max_seq_len=ctx_len)
    warmup_tcfg = TrainConfig(
        seed=42,
        micro_batch_size=8,
        gradient_accumulation_steps=2,
        max_steps=warmup_steps,
        learning_rate=4.0e-4,
        min_learning_rate=1.0e-4,
        warmup_steps=max(5, warmup_steps // 10),
        weight_decay=0.05,
        grad_clip=1.0,
        log_interval=max(10, warmup_steps // 4),
        max_vram_gb=7.5,
    )
    warmup_dir = ckpt_root / "shared_warmup"
    warmup_summary = train_sequence_experiment(
        warmup_model,
        tokenizer,
        warmup_examples,
        warmup_tcfg,
        checkpoint_dir=warmup_dir,
        log_path=log_root / "shared_warmup.jsonl",
        curriculum=False,
        verbose=True,
    )
    warmup_ckpt = warmup_dir / "final.pt"
    warmup_eval = evaluate_model_on_tasks(
        warmup_ckpt, tok_path, eval_tasks, num_samples=3, max_new_tokens=72, eval_failure_recovery=True, seed=42
    )
    print(f"Shared Warmup Eval: greedy_pass@1={warmup_eval['greedy_pass_at_1']}, pass@3={warmup_eval['pass_at_3']}, recovery={warmup_eval['failure_recovery_rate']}")

    # 3. Collect execution-grounded rollouts on train_evolve
    print(f"\n=== Collecting Execution-Grounded Rollouts on {len(evolve_tasks)} Evolve Tasks ===")
    rollouts = _collect_rollouts(warmup_ckpt, tok_path, evolve_tasks, num_samples=5, seed=42)
    _save_jsonl(data_dir / "rollouts.jsonl", [r.to_dict() for r in rollouts])

    passing_records = [r for r in rollouts if r.execution_result["passed"]]
    failing_records = [r for r in rollouts if not r.execution_result["passed"]]
    fail_cat_counts = Counter(r.failure_category for r in failing_records)
    print(
        f"Rollouts: total={len(rollouts)} | passed={len(passing_records)} "
        f"({len({r.task_id for r in passing_records})}/{len(evolve_tasks)} unique tasks) | "
        f"failed={len(failing_records)} | failure_cats={dict(fail_cat_counts)}"
    )

    # Prepare condition training sets
    task_by_id = {t.task_id: t for t in evolve_tasks}

    # Condition A & B datasets: all evolve tasks with canonical reference solutions
    examples_A_B = _encode_sft_list(evolve_tasks, tokenizer, max_seq_len=ctx_len)

    # Condition C: Verified passing rollouts only (deduplicated by task_id + attempt code)
    seen_pass_keys: set[tuple[str, str]] = set()
    examples_C: list[EncodedExample] = []
    for r in passing_records:
        key = (r.task_id, r.model_generated_attempt)
        if key in seen_pass_keys:
            continue
        seen_pass_keys.add(key)
        t = task_by_id[r.task_id]
        _, pass_body = split_signature_and_body(r.model_generated_attempt)
        examples_C.append(
            encode_prompt_completion(
                tokenizer,
                format_task_prompt(t),
                f"{pass_body}\n<|end|>",
                max_seq_len=ctx_len,
                difficulty=t.difficulty,
                meta={"task_id": t.task_id, "kind": "verified_success"},
            )
        )

    # Condition D (ION Evolve): Verified passing rollouts + structured failure-feedback & verified corrections
    # Balance passing (<|solution|>) and failure-correction (<|correction|>) traces 1:1 when both exist
    examples_D_fail: list[EncodedExample] = []
    seen_fail_keys: set[tuple[str, str]] = set()
    for r in failing_records:
        key = (r.task_id, r.model_generated_attempt)
        if key in seen_fail_keys:
            continue
        seen_fail_keys.add(key)
        t = task_by_id[r.task_id]
        fb_prompt = format_feedback_prompt(r)
        _, corr_body = split_signature_and_body(r.corrected_solution)
        corr_comp = f"{corr_body}\n<|end|>"
        examples_D_fail.append(
            encode_prompt_completion(
                tokenizer,
                fb_prompt,
                corr_comp,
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

    conditions: list[tuple[str, list[EncodedExample], bool]] = [
        ("A_standard_sft", examples_A_B, False),
        ("B_curriculum", examples_A_B, True),
        ("C_success_only", examples_C, False),
        ("D_ion_evolve", examples_D, False),
    ]

    results_by_condition: dict[str, Any] = {}
    for cond_name, cond_examples, use_curr in conditions:
        if not cond_examples:
            print(f"[WARN] Condition {cond_name} has 0 examples; skipping training.")
            results_by_condition[cond_name] = {"skipped": True, "reason": "0 examples"}
            continue

        seed_runs: list[dict[str, Any]] = []
        for seed in seeds:
            _cooldown_if_warm(threshold_c=82, pause_sec=3.0)
            print(f"\n--- Running {cond_name} (seed={seed}, examples={len(cond_examples)}, steps={exp_steps}) ---")
            m, _ = load_checkpoint(warmup_ckpt, device="cpu")
            tcfg = TrainConfig(
                seed=seed,
                micro_batch_size=8,
                gradient_accumulation_steps=2,
                max_steps=exp_steps,
                learning_rate=3.0e-4,
                min_learning_rate=5.0e-5,
                warmup_steps=max(5, exp_steps // 10),
                weight_decay=0.05,
                grad_clip=1.0,
                log_interval=max(10, exp_steps // 5),
                max_vram_gb=7.5,
            )
            run_ckpt_dir = ckpt_root / f"{cond_name}_seed{seed}"
            run_log = log_root / f"{cond_name}_seed{seed}.jsonl"
            train_res = train_sequence_experiment(
                m,
                tokenizer,
                cond_examples,
                tcfg,
                checkpoint_dir=run_ckpt_dir,
                log_path=run_log,
                curriculum=use_curr,
                verbose=True,
            )
            eval_res = evaluate_model_on_tasks(
                run_ckpt_dir / "final.pt",
                tok_path,
                eval_tasks,
                num_samples=3,
                max_new_tokens=72,
                eval_failure_recovery=True,
                seed=seed,
            )
            print(
                f"  Eval {cond_name} seed={seed}: greedy_pass@1={eval_res['greedy_pass_at_1']}, "
                f"sampled_pass@1={eval_res['sampled_pass_at_1']}, pass@3={eval_res['pass_at_3']}, "
                f"recovery={eval_res['failure_recovery_rate']}, lat={eval_res['mean_inference_latency_ms']}ms"
            )
            seed_runs.append({"seed": seed, "train": train_res, "eval": eval_res})

        results_by_condition[cond_name] = {
            "num_unique_examples": len(cond_examples),
            "curriculum": use_curr,
            "seeds": seed_runs,
            "aggregate": {
                "greedy_pass_at_1": summarize_multi_seed([r["eval"]["greedy_pass_at_1"] for r in seed_runs]),
                "sampled_pass_at_1": summarize_multi_seed([r["eval"]["sampled_pass_at_1"] for r in seed_runs]),
                "pass_at_3": summarize_multi_seed([r["eval"]["pass_at_3"] for r in seed_runs]),
                "failure_recovery_rate": summarize_multi_seed(
                    [r["eval"]["failure_recovery_rate"] for r in seed_runs if r["eval"]["failure_recovery_rate"] is not None]
                )
                if any(r["eval"]["failure_recovery_rate"] is not None for r in seed_runs)
                else None,
                "train_tokens": summarize_multi_seed([float(r["train"]["total_tokens"]) for r in seed_runs]),
                "train_elapsed_sec": summarize_multi_seed([float(r["train"]["elapsed_sec"]) for r in seed_runs]),
                "peak_vram_mb": summarize_multi_seed([float(r["train"]["peak_vram_mb"]) for r in seed_runs]),
                "inference_latency_ms": summarize_multi_seed([float(r["eval"]["mean_inference_latency_ms"]) for r in seed_runs]),
            },
        }

    out_report = {
        "mode": tag,
        "seeds": seeds,
        "warmup_steps": warmup_steps,
        "exp_steps": exp_steps,
        "split_verification": leak_report,
        "rollout_summary": {
            "total_rollouts": len(rollouts),
            "passed_rollouts": len(passing_records),
            "unique_passed_tasks": len({r.task_id for r in passing_records}),
            "failed_rollouts": len(failing_records),
            "failure_categories": dict(fail_cat_counts),
            "examples_A_B": len(examples_A_B),
            "examples_C_success_only": len(examples_C),
            "examples_D_ion_evolve": len(examples_D),
        },
        "ion_v01_baseline_eval": base_eval,
        "shared_warmup": {"train": warmup_summary, "eval": warmup_eval},
        "conditions": results_by_condition,
    }

    out_path = ROOT / "experiments" / f"evolve_{tag}_results.json"
    out_path.write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full experiment report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
