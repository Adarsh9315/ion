"""Tests for Phase 11 Task 1 (evaluation correctness) & Task 2 (repetition controls)."""

from __future__ import annotations

from pathlib import Path

import torch

from ion.evolve import build_task_suite, canonical_failure_bucket, execute_in_sandbox
from ion.evolve.eval import evaluate_hidden_independent, verify_no_eval_leakage_in_files
from ion.inference import GenerationConfig, IONGenerator
from ion.model import IONConfig, IONModel
from ion.tokenizer import BPETokenizer
from ion.training import save_checkpoint


def test_canonical_failure_buckets() -> None:
    tests = ["assert fn(2) == 4"]

    # syntax
    res_syn = execute_in_sandbox("def fn(x):\n    return (", "fn", tests)
    assert canonical_failure_bucket("def fn(x):\n    return (", res_syn) == "syntax"

    # import
    res_imp = execute_in_sandbox("def fn(x):\n    import non_existent_pkg_xyz\n    return x", "fn", tests)
    assert canonical_failure_bucket("def fn(x):\n    import non_existent_pkg_xyz\n    return x", res_imp) == "import"

    # runtime
    res_rt = execute_in_sandbox("def fn(x):\n    return unknown_var + x", "fn", tests)
    assert canonical_failure_bucket("def fn(x):\n    return unknown_var + x", res_rt) == "runtime"

    # timeout
    res_to = execute_in_sandbox("def fn(x):\n    while True:\n        pass", "fn", tests, timeout_sec=0.4)
    assert canonical_failure_bucket("def fn(x):\n    while True:\n        pass", res_to) == "timeout"

    # logical
    res_log = execute_in_sandbox("def fn(x):\n    return x + 1", "fn", tests)
    assert canonical_failure_bucket("def fn(x):\n    return x + 1", res_log) == "logical"

    # empty
    res_emp = execute_in_sandbox("", "fn", tests)
    assert canonical_failure_bucket("", res_emp) == "empty"

    # passed
    res_ok = execute_in_sandbox("def fn(x):\n    return x * x", "fn", tests)
    assert canonical_failure_bucket("def fn(x):\n    return x * x", res_ok) == "passed"


def test_hidden_eval_no_leakage_against_v02_corpus() -> None:
    splits = build_task_suite(verify_references=False)
    train_tasks = splits["train_warmup"] + splits["train_evolve"]
    eval_tasks = splits["hidden_eval"]
    assert len(eval_tasks) == 42

    root = Path(__file__).resolve().parents[1]
    corpus_files = [
        root / "datasets" / "processed" / "ion_v02_50m" / "train.jsonl",
        root / "datasets" / "processed" / "ion_v02_50m" / "val.jsonl",
    ]
    res = verify_no_eval_leakage_in_files(train_tasks, eval_tasks, corpus_jsonl_paths=corpus_files)
    assert res["leak_free"] is True
    assert res["corpus_prompt_hits"] == 0
    assert res["corpus_solution_hits"] == 0


def test_independent_eval_reproducibility_and_repetition_controls(tmp_path: Path) -> None:
    tok = BPETokenizer(vocab_size=350)
    tok.train(["def foo(x):\n    return x + 1\n" * 5] * 8, min_frequency=2)
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)

    cfg = IONConfig(
        name="ion-tiny-eval",
        vocab_size=tok.vocab_size,
        context_length=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
    )
    model = IONModel(cfg)
    ckpt_path = tmp_path / "m.pt"
    save_checkpoint(ckpt_path, model, step=1)

    splits = build_task_suite(verify_references=False)
    eval_sub = splits["hidden_eval"][:3]

    out1 = evaluate_hidden_independent(ckpt_path, tok_path, eval_sub, max_new_tokens=16, pass3_num_samples=3, seed=42)
    out2 = evaluate_hidden_independent(ckpt_path, tok_path, eval_sub, max_new_tokens=16, pass3_num_samples=3, seed=42)
    assert out1["metrics"] == out2["metrics"]
    assert out1["per_task_results"] == out2["per_task_results"]

    # Verify no_repeat_ngram_size=2 blocks repeated 2-grams
    gen = IONGenerator.from_checkpoint(ckpt_path, tok_path)
    rcfg = GenerationConfig(max_new_tokens=20, do_sample=False, repetition_penalty=1.25, no_repeat_ngram_size=2, stop_on_eos=False)
    seq = gen.generate_ids([tok.bos_id, 10, 11], rcfg)
    bigrams = [tuple(seq[i : i + 2]) for i in range(len(seq) - 1)]
    assert len(bigrams) == len(set(bigrams))
