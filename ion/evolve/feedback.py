"""Structured failure classification, verification, and ION Evolve formatting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ion.evolve.sandbox import ExecutionResult, execute_in_sandbox, extract_python_code
from ion.evolve.tasks import CodingTask


@dataclass
class AttemptRecord:
    """Structured capture of a model attempt, execution failure analysis, and verified correction."""

    task_id: str
    category: str
    difficulty: int
    original_problem: str
    entry_point: str
    raw_model_output: str
    model_generated_attempt: str
    execution_result: dict[str, Any]
    failed_test_cases: list[dict[str, Any]]
    failure_category: str
    secondary_causes: list[str]
    corrected_solution: str
    verification_result: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_failure(task: CodingTask, attempt_code: str, exec_res: ExecutionResult) -> tuple[str, list[str]]:
    """Classify failure into primary category plus secondary diagnostic signals.

    Avoids assuming a single obvious cause by recording all observed signals.
    """
    if exec_res.passed:
        return "none", []

    signals: list[str] = []

    if not attempt_code.strip():
        return "empty_or_unparseable", ["empty_code"]

    if exec_res.timed_out:
        signals.append("timeout")
        return "timeout_or_infinite_loop", signals

    exc_type = exec_res.exception_type or ""

    if not exec_res.syntax_valid:
        if exc_type == "IndentationError":
            signals.extend(["syntax_invalid", "indentation_mismatch"])
            return "indentation_error", signals
        signals.append("syntax_invalid")
        return "syntax_error", signals

    if exc_type == "MissingEntryPoint":
        signals.append("wrong_or_missing_function_name")
        return "wrong_signature_or_missing_entrypoint", signals

    if exc_type in ("NameError", "ImportError", "ModuleNotFoundError", "UnboundLocalError"):
        signals.append(f"runtime_{exc_type.lower()}")

    if exc_type in ("TypeError", "AttributeError"):
        signals.append(f"type_mismatch_{exc_type.lower()}")

    if exc_type in ("IndexError", "KeyError", "ZeroDivisionError", "RecursionError"):
        signals.append(f"boundary_runtime_{exc_type.lower()}")

    # Check if expected exception was NOT raised in error_handling tasks
    for ft in exec_res.failed_tests:
        t_str = ft.get("test", "")
        err_msg = ft.get("error_msg", "")
        err_type = ft.get("error_type", "")
        if "raises" in t_str.lower() or "did not raise" in err_msg.lower() or err_type == "FailedToRaise":
            signals.append("missing_exception_raise")
        if any(k in t_str for k in ("[]", "''", '""', "(0", "(-", "None")):
            signals.append("edge_case_input_failed")

    if exec_res.num_passed > 0:
        signals.append(f"partial_pass_{exec_res.num_passed}_of_{exec_res.num_total}")
    else:
        signals.append("zero_tests_passed")

    # Determine primary category from prioritized signals
    if "missing_exception_raise" in signals or task.category == "error_handling" and exec_res.num_passed > 0:
        primary = "missing_exception_handling"
    elif any(s.startswith("runtime_") for s in signals):
        primary = "name_or_import_error"
    elif any(s.startswith("type_mismatch_") for s in signals):
        primary = "type_or_signature_error"
    elif any(s.startswith("boundary_runtime_") for s in signals) or (
        "edge_case_input_failed" in signals and exec_res.num_passed > 0
    ):
        primary = "boundary_edge_case_failure"
    elif exec_res.num_passed > 0:
        primary = "partial_logic_failure"
    else:
        primary = "complete_logic_failure"

    return primary, list(dict.fromkeys(signals))


def canonical_failure_bucket(attempt_code: str, exec_res: ExecutionResult) -> str:
    """Map an execution result to canonical {passed, empty, syntax, import, runtime, timeout, logical}."""
    if exec_res.passed:
        return "passed"
    if not attempt_code.strip():
        return "empty"
    if exec_res.timed_out:
        return "timeout"
    if not exec_res.syntax_valid:
        return "syntax"
    exc = exec_res.exception_type or ""
    if exc in ("ImportError", "ModuleNotFoundError"):
        return "import"
    if exc in ("AssertionError", ""):
        return "logical"
    return "runtime"


def split_signature_and_body(solution: str) -> tuple[str, str]:
    """Split a single-function Python solution into (def_signature_line, body)."""
    lines = solution.strip().splitlines()
    if not lines:
        return "", ""
    return lines[0].rstrip(), "\n".join(lines[1:])


def reconstruct_candidate(task: CodingTask, raw_completion: str) -> str:
    """Reconstruct full function code from a body completion (or full function output)."""
    cleaned = raw_completion
    for stop_tok in ("<|end|>", "<|feedback|>", "<|attempt|>", "<|task|>", "<|eos|>"):
        if stop_tok in cleaned:
            cleaned = cleaned.split(stop_tok, 1)[0]
    cleaned = cleaned.rstrip()
    sig_line, _ = split_signature_and_body(task.reference_solution)
    if f"def {task.entry_point}(" in cleaned:
        return extract_python_code(cleaned, task.entry_point)
    # Reattach signature header if model completed the indented body
    if not cleaned.strip():
        return ""
    candidate = f"{sig_line}\n{cleaned}"
    return extract_python_code(candidate, task.entry_point)


def evaluate_and_record_attempt(
    task: CodingTask,
    raw_model_output: str,
    timeout_sec: float = 2.0,
) -> AttemptRecord:
    """Execute a model attempt, classify any failure, and verify the corrected solution."""
    attempt_code = reconstruct_candidate(task, raw_model_output)
    exec_res = execute_in_sandbox(attempt_code, task.entry_point, task.test_cases, timeout_sec=timeout_sec)
    primary_cat, secondary = classify_failure(task, attempt_code, exec_res)

    if exec_res.passed:
        corrected = attempt_code
        verify_res = exec_res
    else:
        corrected = task.reference_solution
        verify_res = execute_in_sandbox(corrected, task.entry_point, task.test_cases, timeout_sec=timeout_sec)
        if not verify_res.passed:
            raise RuntimeError(f"Reference solution for task {task.task_id} failed verification: {verify_res}")

    return AttemptRecord(
        task_id=task.task_id,
        category=task.category,
        difficulty=task.difficulty,
        original_problem=task.prompt,
        entry_point=task.entry_point,
        raw_model_output=raw_model_output,
        model_generated_attempt=attempt_code,
        execution_result=exec_res.to_dict(),
        failed_test_cases=exec_res.failed_tests,
        failure_category=primary_cat,
        secondary_causes=secondary,
        corrected_solution=corrected,
        verification_result=verify_res.to_dict(),
    )


def format_task_prompt(task: CodingTask) -> str:
    """Canonical HumanEval-style task prompt ending with the exact def signature line."""
    sig_line, _ = split_signature_and_body(task.reference_solution)
    return (
        f"<|task|>\n"
        f"[Category: {task.category} | Difficulty: {task.difficulty}]\n"
        f"{task.prompt}\n"
        f"<|solution|>\n"
        f"{sig_line}\n"
    )


def format_sft_example(task: CodingTask, solution: str | None = None) -> str:
    """Format a standard supervised or verified-success training sequence."""
    sol = solution if solution is not None else task.reference_solution
    _, body = split_signature_and_body(sol)
    return f"{format_task_prompt(task)}{body}\n<|end|>"


def format_feedback_prompt(record: AttemptRecord) -> str:
    """Format a failure-feedback prompt ending with the target def signature line."""
    ex = record.execution_result
    failed_summary = "; ".join(
        f"test#{ft['test_index']}({ft['error_type']}: {ft['error_msg'][:60]})"
        for ft in record.failed_test_cases[:2]
    ) or (ex.get("exception_msg") or "no tests executed")[:80]
    signals = ", ".join(record.secondary_causes) if record.secondary_causes else "none"
    attempt_body = record.model_generated_attempt.strip() or "# <empty output>"
    sig_line = attempt_body.splitlines()[0] if attempt_body.startswith(f"def {record.entry_point}(") else f"def {record.entry_point}(...):"
    # Prefer exact signature from record if attempt didn't start with it
    if not attempt_body.startswith(f"def {record.entry_point}("):
        corr_sig, _ = split_signature_and_body(record.corrected_solution)
        sig_line = corr_sig
    return (
        f"<|task|>\n"
        f"[Category: {record.category} | Difficulty: {record.difficulty}]\n"
        f"{record.original_problem}\n"
        f"<|attempt|>\n"
        f"{attempt_body}\n"
        f"<|feedback|>\n"
        f"Status: FAILED ({ex['num_passed']}/{ex['num_total']} tests passed)\n"
        f"Failure Category: {record.failure_category} (signals: {signals})\n"
        f"Failed Cases: {failed_summary}\n"
        f"<|correction|>\n"
        f"{sig_line}\n"
    )


def format_correction_example(record: AttemptRecord) -> str:
    """Format a complete failure-aware correction training sequence for ION Evolve (Condition D)."""
    _, corr_body = split_signature_and_body(record.corrected_solution)
    return f"{format_feedback_prompt(record)}{corr_body}\n<|end|>"
