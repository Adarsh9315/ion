"""ION Evolve: execution-grounded task generation, isolated sandbox, failure feedback, and evaluation."""

from ion.evolve.sandbox import ExecutionResult, execute_in_sandbox, extract_python_code
from ion.evolve.tasks import CodingTask, build_task_suite, verify_no_split_leakage
from ion.evolve.feedback import (
    AttemptRecord,
    canonical_failure_bucket,
    classify_failure,
    evaluate_and_record_attempt,
    format_correction_example,
    format_sft_example,
    reconstruct_candidate,
    split_signature_and_body,
)

__all__ = [
    "AttemptRecord",
    "CodingTask",
    "ExecutionResult",
    "build_task_suite",
    "canonical_failure_bucket",
    "classify_failure",
    "evaluate_and_record_attempt",
    "execute_in_sandbox",
    "extract_python_code",
    "format_correction_example",
    "format_sft_example",
    "reconstruct_candidate",
    "split_signature_and_body",
    "verify_no_split_leakage",
]
