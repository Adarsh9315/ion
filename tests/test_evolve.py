"""Unit tests for ION Evolve task generator, isolated sandbox, failure feedback, and split isolation."""

from __future__ import annotations

from pathlib import Path

from ion.evolve import (
    build_task_suite,
    evaluate_and_record_attempt,
    execute_in_sandbox,
    extract_python_code,
    format_correction_example,
    format_sft_example,
    verify_no_split_leakage,
)


def test_task_suite_references_and_no_leakage() -> None:
    splits = build_task_suite(verify_references=True)
    assert len(splits["train_warmup"]) >= 28
    assert len(splits["train_evolve"]) >= 84
    assert len(splits["hidden_eval"]) == 42

    leak = verify_no_split_leakage(
        splits["train_warmup"] + splits["train_evolve"],
        splits["hidden_eval"],
    )
    assert leak["verified_disjoint"] is True
    assert leak["entry_point_overlap"] == 0


def test_sandbox_timeout_and_error_classification() -> None:
    splits = build_task_suite(verify_references=False)
    task = splits["train_evolve"][0]

    # Syntax error
    rec_syn = evaluate_and_record_attempt(task, f"def {task.entry_point}(nums):\n    return [", timeout_sec=1.5)
    assert rec_syn.failure_category == "syntax_error"
    assert rec_syn.verification_result["passed"] is True

    # Infinite loop timeout
    rec_to = evaluate_and_record_attempt(task, f"def {task.entry_point}(nums):\n    while True:\n        pass", timeout_sec=0.5)
    assert rec_to.failure_category == "timeout_or_infinite_loop"

    # Wrong logic -> correction formatting
    rec_logic = evaluate_and_record_attempt(task, f"def {task.entry_point}(nums):\n    return -999", timeout_sec=1.5)
    assert rec_logic.failure_category in ("complete_logic_failure", "partial_logic_failure")
    corr_text = format_correction_example(rec_logic)
    assert "<|feedback|>" in corr_text and "<|correction|>" in corr_text
    assert "<|solution|>" in format_sft_example(task)


def test_extract_python_code_from_fenced_and_delimited() -> None:
    raw = "```python\ndef foo(x):\n    return x + 1\n```\n<|end|>extra"
    assert extract_python_code(raw, "foo") == "def foo(x):\n    return x + 1"
