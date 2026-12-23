"""Phase 11 comprehensive evaluation for ION Base v0.3 checkpoints.

Measures:
- Split losses & perplexity (train/val/test .bin)
- Per-domain & per-language held-out test losses (test.jsonl)
- Leakage check against hidden_eval (42 tasks)
- Zero-shot & Stage-0 warmup readiness on train_evolve (144 tasks)
- Independent hidden evaluation (42 tasks, Pass@1, Pass@3, failure breakdown)
- 6-regime decoding benchmark (Base + Stage-0 Warmup)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
from scripts.run_v03_eval_and_decoding import run_decoding_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ION Base v0.3 checkpoint")
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "seed42" / "best.pt"))
    parser.add_argument("--tok", type=str, default=str(ROOT / "checkpoints" / "ion_base_v03_100m" / "tokenizer.json"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "datasets" / "processed" / "ion_v03_100m"))
    parser.add_argument("--tag", type=str, default="ion_base_v03_100m")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    tok_path = Path(args.tok)
    data_dir = Path(args.data_dir)
    tag = args.tag

    model, ckpt_meta = load_checkpoint(ckpt_path, device=device)
    model.eval()
    tok = BPETokenizer.load(tok_path)

    print(f"=== Evaluating {tag} ({ckpt_path.name}, step={ckpt_meta['step']}) ===", flush=True)
    train_loss, train_ppl = eval_memmap_loss(model, data_dir / "train.bin", seq_len=model.config.context_length, max_batches=120)
    val_loss, val_ppl = eval_memmap_loss(model, data_dir / "val.bin", seq_len=model.config.context_length, max_batches=120)
    test_loss, test_ppl = eval_memmap_loss(model, data_dir / "test.bin", seq_len=model.config.context_length, max_batches=120)
    print(f"  Train loss={train_loss} (PPL={train_ppl}) | Val loss={val_loss} (PPL={val_ppl}) | Test loss={test_loss} (PPL={test_ppl})", flush=True)

    domain_eval = eval_domain_test_loss(model, tok, data_dir / "test.jsonl", max_per_bucket=80)
    print("  Domain breakdown:", json.dumps(domain_eval["by_domain"]), flush=True)
    print("  Language breakdown:", json.dumps(domain_eval["by_language"]), flush=True)

    gen_stats = measure_repetition_and_samples(ckpt_path, tok_path)
    print(f"  Greedy 4-gram rep={gen_stats['mean_greedy_rep_4gram']} | Distinct-2={gen_stats['mean_greedy_distinct_2']}", flush=True)

    # Free GPU copy before spawning evaluation generators
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    splits = build_task_suite(verify_references=False)
    warmup_tasks = splits["train_warmup"]
    evolve_tasks = splits["train_evolve"]
    eval_tasks = splits["hidden_eval"]

    leak_check = verify_no_eval_leakage_in_files(
        warmup_tasks + evolve_tasks,
        eval_tasks,
        corpus_jsonl_paths=[data_dir / "train.jsonl", data_dir / "val.jsonl"],
    )
    print("  Leakage verification:", json.dumps(leak_check), flush=True)

    print("\n=== train_evolve Readiness Gate (144 tasks) ===", flush=True)
    gate_zeroshot = evaluate_model_on_tasks(
        ckpt_path, tok_path, evolve_tasks, num_samples=3, max_new_tokens=96, eval_failure_recovery=False, seed=args.seed
    )
    print(
        f"  Zero-shot train_evolve: greedy={gate_zeroshot['greedy_pass_at_1']} "
        f"({gate_zeroshot['greedy_passed_count']}/144), pass@3={gate_zeroshot['pass_at_3']}",
        flush=True,
    )

    warmup_model, _ = load_checkpoint(ckpt_path, device="cpu")
    warmup_examples = []
    for t in warmup_tasks:
        _, body = split_signature_and_body(t.reference_solution)
        warmup_examples.append(
            encode_prompt_completion(tok, format_task_prompt(t), f"{body}\n<|end|>", max_seq_len=512, difficulty=t.difficulty)
        )
    warmup_dir = ROOT / "checkpoints" / tag / "readiness_warmup"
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
        log_path=ROOT / "logs" / f"{tag}_readiness_warmup.jsonl",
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
        f"cats={gate_warmup['by_category_greedy']} | fails={gate_warmup['failure_category_counts']}",
        flush=True,
    )

    print("\n=== Independent Hidden Evaluation (42 tasks) — Base ===", flush=True)
    eval_hidden_base = evaluate_hidden_independent(
        ckpt_path,
        tok_path,
        eval_tasks,
        max_new_tokens=112,
        pass3_num_samples=3,
        seed=args.seed,
        output_json_path=ROOT / "experiments" / f"{tag}_hidden_base.json",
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
        output_json_path=ROOT / "experiments" / f"{tag}_hidden_warmup.json",
    )
    print("  Hidden Warmup metrics:", json.dumps(eval_hidden_warmup["metrics"]), flush=True)
    print("  Hidden Warmup by_category:", json.dumps(eval_hidden_warmup["by_category"]), flush=True)

    print("\n=== 6-Regime Decoding Benchmark ===", flush=True)
    dec_bench = run_decoding_benchmark(ckpt_path, warmup_dir / "final.pt", tok_path, eval_tasks, seed=args.seed)
    dec_out = ROOT / "experiments" / f"decoding_benchmark_{tag}.json"
    dec_out.write_text(json.dumps(dec_bench, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "ckpt_step": ckpt_meta["step"],
        "split_losses": {
            "train": {"loss": train_loss, "ppl": train_ppl},
            "val": {"loss": val_loss, "ppl": val_ppl},
            "test": {"loss": test_loss, "ppl": test_ppl},
            "generalization_gap_test_minus_train": round(test_loss - train_loss, 4),
        },
        "domain_and_language_test": domain_eval,
        "generation_and_repetition": gen_stats,
        "leakage_check": leak_check,
        "evolve_readiness_gate": {
            "zeroshot": {k: v for k, v in gate_zeroshot.items() if k != "task_results"},
            "after_stage0_warmup": {
                "warmup_train": warmup_train,
                **{k: v for k, v in gate_warmup.items() if k != "task_results"},
            },
        },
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
    out_path = ROOT / "experiments" / f"{tag}_eval.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved v0.3 evaluation summary to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
