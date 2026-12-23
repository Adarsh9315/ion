"""Phase 12: Evaluate ION v0.4 250M MHA-8 scaling curve milestones & final v0.4 vs v0.3 comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.evolve import build_task_suite
from ion.evolve.eval import (
    evaluate_hidden_independent,
    evaluate_model_on_tasks,
    verify_no_eval_leakage_in_files,
)
from ion.evolve.feedback import format_task_prompt, split_signature_and_body
from ion.evolve.trainer_seq import encode_prompt_completion, train_sequence_experiment
from ion.tokenizer import BPETokenizer
from ion.training import TrainConfig, load_checkpoint
from scripts.eval_ion_v02 import eval_domain_test_loss, eval_memmap_loss, measure_repetition_and_samples
from scripts.run_ablations_v03 import eval_strided_memmap_loss
from scripts.run_v03_eval_and_decoding import run_decoding_benchmark


def _evaluate_checkpoint_losses(
    ckpt_path: Path,
    data_dir: Path,
    tok: BPETokenizer,
    label: str,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(ckpt_path, device=device)
    model.eval()
    ctx = model.config.context_length
    tr_strided_loss, tr_strided_ppl = eval_strided_memmap_loss(data_dir / "train.bin", model, seq_len=ctx, num_batches=80)
    va_strided_loss, va_strided_ppl = eval_strided_memmap_loss(data_dir / "val.bin", model, seq_len=ctx, num_batches=80)
    te_strided_loss, te_strided_ppl = eval_strided_memmap_loss(data_dir / "test.bin", model, seq_len=ctx, num_batches=80)
    va_prefix_loss, va_prefix_ppl = eval_memmap_loss(model, data_dir / "val.bin", seq_len=ctx, max_batches=120)
    te_prefix_loss, te_prefix_ppl = eval_memmap_loss(model, data_dir / "test.bin", seq_len=ctx, max_batches=120)
    dom_test = eval_domain_test_loss(model, tok, data_dir / "test.jsonl", max_per_bucket=80)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    step = int(meta.get("step", 0))
    exposed_tokens = step * 16384
    return {
        "label": label,
        "checkpoint": str(ckpt_path),
        "step": step,
        "exposed_tokens": exposed_tokens,
        "exposed_millions": round(exposed_tokens / 1_000_000, 2),
        "strided_split": {
            "train": {"loss": tr_strided_loss, "ppl": tr_strided_ppl},
            "val": {"loss": va_strided_loss, "ppl": va_strided_ppl},
            "test": {"loss": te_strided_loss, "ppl": te_strided_ppl},
            "generalization_gap_test_minus_train": round(te_strided_loss - tr_strided_loss, 4),
        },
        "prefix_split_eval_v03_compat": {
            "val": {"loss": va_prefix_loss, "ppl": va_prefix_ppl},
            "test": {"loss": te_prefix_loss, "ppl": te_prefix_ppl},
        },
        "domain_and_language_test": dom_test,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ION Base v0.4 250M scaling milestones & capability suite")
    parser.add_argument("--run-dir", type=str, default=str(ROOT / "checkpoints" / "ion_base_v04_250m" / "seed42"))
    parser.add_argument("--v03-ckpt", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "seed42" / "best.pt"))
    parser.add_argument("--tok", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "tokenizer.json"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_v03_100m"))
    parser.add_argument("--tag", type=str, default="ion_base_v04_250m")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    data_dir = Path(args.data_dir)
    tok_path = Path(args.tok)
    tok = BPETokenizer.load(tok_path)

    # 1. Evaluate consistent token milestones across v0.3-100m and v0.4-250m
    print("=== Evaluating Scaling Curve Milestones ===", flush=True)
    milestone_rows: list[dict[str, Any]] = []
    v03_ckpt = Path(args.v03_ckpt)
    if v03_ckpt.exists():
        m_v03 = _evaluate_checkpoint_losses(v03_ckpt, data_dir, tok, "v0.3_100m_control")
        milestone_rows.append(m_v03)
        print(
            f"  [v0.3_100m_control] step={m_v03['step']} ({m_v03['exposed_millions']}M) | "
            f"strided_val={m_v03['strided_split']['val']} | strided_test={m_v03['strided_split']['test']}",
            flush=True,
        )

    milestone_dir = run_dir / "milestones"
    if milestone_dir.exists():
        for ckpt_p in sorted(milestone_dir.glob("step_*.pt")):
            row = _evaluate_checkpoint_losses(ckpt_p, data_dir, tok, f"v0.4_{ckpt_p.stem}")
            milestone_rows.append(row)
            print(
                f"  [{row['label']}] step={row['step']} ({row['exposed_millions']}M) | "
                f"strided_val={row['strided_split']['val']} | strided_test={row['strided_split']['test']}",
                flush=True,
            )

    best_ckpt = run_dir / "best.pt"
    latest_ckpt = run_dir / "latest.pt"
    target_ckpt = best_ckpt if best_ckpt.exists() else latest_ckpt
    best_row = _evaluate_checkpoint_losses(target_ckpt, data_dir, tok, f"v0.4_{target_ckpt.stem}")
    print(
        f"  [{best_row['label']}] step={best_row['step']} ({best_row['exposed_millions']}M) | "
        f"strided_val={best_row['strided_split']['val']} | strided_test={best_row['strided_split']['test']}",
        flush=True,
    )

    # 2. Evaluate generation repetition + full independent capability suite on target checkpoint
    gen_stats = measure_repetition_and_samples(target_ckpt, tok_path)
    print(f"  Greedy 4-gram rep={gen_stats['mean_greedy_rep_4gram']} | Distinct-2={gen_stats['mean_greedy_distinct_2']}", flush=True)

    splits = build_task_suite(verify_references=False)
    warmup_tasks = splits["train_warmup"]
    evolve_tasks = splits["train_evolve"]
    eval_tasks = splits["hidden_eval"]

    leak_check = verify_no_eval_leakage_in_files(
        warmup_tasks + evolve_tasks,
        eval_tasks,
        corpus_jsonl_paths=[data_dir / "train.jsonl", data_dir / "val.jsonl", data_dir / "test.jsonl"],
    )
    print("  Leakage verification:", json.dumps(leak_check), flush=True)

    print("\n=== train_evolve Readiness Gate (144 tasks) ===", flush=True)
    gate_zeroshot = evaluate_model_on_tasks(
        target_ckpt, tok_path, evolve_tasks, num_samples=3, max_new_tokens=96, eval_failure_recovery=False, seed=args.seed
    )
    print(
        f"  Zero-shot train_evolve: greedy={gate_zeroshot['greedy_pass_at_1']} "
        f"({gate_zeroshot['greedy_passed_count']}/144), pass@3={gate_zeroshot['pass_at_3']}",
        flush=True,
    )

    warmup_model, _ = load_checkpoint(target_ckpt, device="cpu")
    warmup_examples = []
    for t in warmup_tasks:
        _, body = split_signature_and_body(t.reference_solution)
        warmup_examples.append(
            encode_prompt_completion(tok, format_task_prompt(t), f"{body}\n<|end|>", max_seq_len=512, difficulty=t.difficulty)
        )
    warmup_dir = ROOT / "checkpoints" / args.tag / "readiness_warmup"
    warmup_train = train_sequence_experiment(
        warmup_model,
        tok,
        warmup_examples,
        TrainConfig(
            seed=args.seed,
            micro_batch_size=8,
            gradient_accumulation_steps=2,
            max_steps=75,
            learning_rate=4e-4,
            min_learning_rate=1e-4,
            warmup_steps=7,
            weight_decay=0.05,
            log_interval=25,
        ),
        checkpoint_dir=warmup_dir,
        log_path=ROOT / "logs" / f"{args.tag}_readiness_warmup.jsonl",
        verbose=True,
    )
    del warmup_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gate_warmup = evaluate_model_on_tasks(
        warmup_dir / "final.pt", tok_path, evolve_tasks, num_samples=3, max_new_tokens=96, eval_failure_recovery=False, seed=args.seed
    )
    print(
        f"  Stage-0 Warmup train_evolve: greedy={gate_warmup['greedy_pass_at_1']} "
        f"({gate_warmup['greedy_passed_count']}/144), pass@3={gate_warmup['pass_at_3']} | "
        f"cats={gate_warmup['by_category_greedy']}",
        flush=True,
    )

    print("\n=== Independent Hidden Evaluation (42 tasks) — Base ===", flush=True)
    eval_hidden_base = evaluate_hidden_independent(
        target_ckpt,
        tok_path,
        eval_tasks,
        max_new_tokens=112,
        pass3_num_samples=3,
        seed=args.seed,
        output_json_path=ROOT / "experiments" / f"{args.tag}_hidden_base.json",
    )
    print("  Hidden Base metrics:", json.dumps(eval_hidden_base["metrics"]), flush=True)

    print("\n=== Independent Hidden Evaluation (42 tasks) — Stage-0 Warmup ===", flush=True)
    eval_hidden_warmup = evaluate_hidden_independent(
        warmup_dir / "final.pt",
        tok_path,
        eval_tasks,
        max_new_tokens=112,
        pass3_num_samples=3,
        seed=args.seed,
        output_json_path=ROOT / "experiments" / f"{args.tag}_hidden_warmup.json",
    )
    print("  Hidden Warmup metrics:", json.dumps(eval_hidden_warmup["metrics"]), flush=True)
    print("  Hidden Warmup by_category:", json.dumps(eval_hidden_warmup["by_category"]), flush=True)

    print("\n=== 6-Regime Decoding Benchmark ===", flush=True)
    dec_bench = run_decoding_benchmark(target_ckpt, warmup_dir / "final.pt", tok_path, eval_tasks, seed=args.seed)
    dec_out = ROOT / "experiments" / f"decoding_benchmark_{args.tag}.json"
    dec_out.write_text(json.dumps(dec_bench, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also evaluate train_evolve readiness at milestone 6,104 (100M) for matched-token comparison if present
    ckpt_100m = milestone_dir / "step_06104.pt"
    v04_100m_gate: dict[str, Any] | None = None
    if ckpt_100m.exists():
        w100_model, _ = load_checkpoint(ckpt_100m, device="cpu")
        w100_dir = ROOT / "checkpoints" / args.tag / "readiness_warmup_100m_milestone"
        w100_train = train_sequence_experiment(
            w100_model,
            tok,
            warmup_examples,
            TrainConfig(
                seed=args.seed,
                micro_batch_size=8,
                gradient_accumulation_steps=2,
                max_steps=75,
                learning_rate=4e-4,
                min_learning_rate=1e-4,
                warmup_steps=7,
                weight_decay=0.05,
                log_interval=75,
            ),
            checkpoint_dir=w100_dir,
            verbose=False,
        )
        del w100_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        g100 = evaluate_model_on_tasks(
            w100_dir / "final.pt", tok_path, evolve_tasks, num_samples=3, max_new_tokens=96, eval_failure_recovery=False, seed=args.seed
        )
        h100 = evaluate_hidden_independent(
            w100_dir / "final.pt", tok_path, eval_tasks, max_new_tokens=112, pass3_num_samples=3, seed=args.seed
        )
        v04_100m_gate = {
            "warmup_train": w100_train,
            "train_evolve": {k: v for k, v in g100.items() if k != "task_results"},
            "hidden_eval_warmup": h100["metrics"],
        }
        print(
            f"  [Matched 100M Milestone step_06104] train_evolve greedy={g100['greedy_pass_at_1']} "
            f"({g100['greedy_passed_count']}/144) | hidden_eval={h100['metrics']}",
            flush=True,
        )

    summary = {
        "tag": args.tag,
        "target_checkpoint": str(target_ckpt),
        "best_evaluation": best_row,
        "scaling_milestones": milestone_rows,
        "generation_and_repetition": gen_stats,
        "leakage_check": leak_check,
        "evolve_readiness_gate": {
            "zeroshot": {k: v for k, v in gate_zeroshot.items() if k != "task_results"},
            "after_stage0_warmup": {
                "warmup_train": warmup_train,
                **{k: v for k, v in gate_warmup.items() if k != "task_results"},
            },
        },
        "matched_100m_milestone_capability": v04_100m_gate,
        "hidden_eval_base": {k: v for k, v in eval_hidden_base.items() if k != "tasks"},
        "hidden_eval_warmup": {k: v for k, v in eval_hidden_warmup.items() if k != "tasks"},
        "decoding_benchmark_summary": [
            {
                "regime": r["regime"],
                "base_prose_and_code": r["base_prose_and_code"],
                "hidden_eval_code": r["hidden_eval_code"],
            }
            for r in dec_bench["regimes"]
        ],
    }
    out_path = ROOT / "experiments" / f"{args.tag}_eval.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full v0.4 evaluation summary to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
