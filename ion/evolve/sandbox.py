"""Isolated subprocess Python execution sandbox for deterministic task verification."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExecutionResult:
    """Deterministic execution outcome of candidate code against unit tests."""

    passed: bool
    num_passed: int
    num_total: int
    syntax_valid: bool
    timed_out: bool
    elapsed_ms: float
    exception_type: str | None
    exception_msg: str | None
    failed_tests: list[dict[str, Any]]
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_python_code(raw_text: str, entry_point: str) -> str:
    """Extract candidate Python code from model completion text."""
    text = raw_text.strip()
    if not text:
        return ""

    # Strip end/feedback delimiters if present
    for stop_tok in ("<|end|>", "<|feedback|>", "<|attempt|>", "<|task|>", "<|eos|>"):
        if stop_tok in text:
            text = text.split(stop_tok, 1)[0].strip()

    # Handle fenced markdown blocks if generated
    fence = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    # If model echoed prompt up to `def <entry_point>`, keep from the target def onward
    def_pattern = re.compile(rf"^def\s+{re.escape(entry_point)}\s*\(", flags=re.MULTILINE)
    m = def_pattern.search(text)
    if m:
        # Keep any helper imports/defs before if minimal, or slice from m.start() if preceded by prose
        prefix = text[: m.start()]
        if prefix.strip() and not all(
            line.strip().startswith(("import ", "from ", "#", "def ", "@")) or line.strip() == ""
            for line in prefix.splitlines()
        ):
            text = text[m.start() :]

    # Trim trailing non-indented non-code chatter after the function body
    lines = text.splitlines()
    kept: list[str] = []
    saw_def = False
    for line in lines:
        stripped = line.strip()
        if not saw_def:
            kept.append(line)
            if line.startswith(f"def {entry_point}") or line.startswith("def "):
                saw_def = True
            continue
        if stripped == "" or line.startswith((" ", "\t", ")", "]", "}")):
            kept.append(line)
        elif stripped.startswith(("def ", "import ", "from ", "@", "#")):
            kept.append(line)
        else:
            break

    return "\n".join(kept).strip()


_RUNNER_TEMPLATE = '''
import json
import sys

sys.setrecursionlimit(256)

CANDIDATE_CODE = {candidate_json}
TESTS = {tests_json}
ENTRY_POINT = {entry_json}

result = {{
    "syntax_valid": True,
    "num_passed": 0,
    "num_total": len(TESTS),
    "exception_type": None,
    "exception_msg": None,
    "failed_tests": [],
}}

namespace = {{}}
try:
    compiled = compile(CANDIDATE_CODE, "<candidate>", "exec")
except SyntaxError as exc:
    result["syntax_valid"] = False
    result["exception_type"] = type(exc).__name__
    result["exception_msg"] = f"line {{exc.lineno}}: {{exc.msg}}"
    print("__SANDBOX_JSON__" + json.dumps(result))
    sys.exit(0)

try:
    exec(compiled, namespace)
except Exception as exc:
    result["exception_type"] = type(exc).__name__
    result["exception_msg"] = str(exc)
    print("__SANDBOX_JSON__" + json.dumps(result))
    sys.exit(0)

if ENTRY_POINT not in namespace or not callable(namespace[ENTRY_POINT]):
    result["exception_type"] = "MissingEntryPoint"
    result["exception_msg"] = f"Function '{{ENTRY_POINT}}' not defined"
    print("__SANDBOX_JSON__" + json.dumps(result))
    sys.exit(0)

fn = namespace[ENTRY_POINT]
for idx, test_expr in enumerate(TESTS):
    try:
        local_env = dict(namespace)
        local_env["fn"] = fn
        exec(test_expr, local_env)
        result["num_passed"] += 1
    except Exception as exc:
        result["failed_tests"].append({{
            "test_index": idx,
            "test": test_expr,
            "error_type": type(exc).__name__,
            "error_msg": str(exc),
        }})

if result["failed_tests"] and result["exception_type"] is None:
    first = result["failed_tests"][0]
    result["exception_type"] = first["error_type"]
    result["exception_msg"] = first["error_msg"]

print("__SANDBOX_JSON__" + json.dumps(result))
'''


def execute_in_sandbox(
    candidate_code: str,
    entry_point: str,
    test_cases: list[str],
    timeout_sec: float = 2.0,
) -> ExecutionResult:
    """Execute candidate Python code against unit tests in an isolated subprocess."""
    if not candidate_code.strip():
        return ExecutionResult(
            passed=False,
            num_passed=0,
            num_total=len(test_cases),
            syntax_valid=False,
            timed_out=False,
            elapsed_ms=0.0,
            exception_type="EmptyCode",
            exception_msg="No candidate code extracted",
            failed_tests=[{"test_index": 0, "test": "non-empty code", "error_type": "EmptyCode", "error_msg": "Empty"}],
        )

    runner_src = _RUNNER_TEMPLATE.format(
        candidate_json=json.dumps(candidate_code),
        tests_json=json.dumps(test_cases),
        entry_json=json.dumps(entry_point),
    )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ion_sb_") as tmp_dir:
        runner_path = Path(tmp_dir) / "run_eval.py"
        runner_path.write_text(runner_src, encoding="utf-8")

        env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": tmp_dir,
            "TMP": tmp_dir,
            "PYTHONNOUSERSITE": "1",
        }

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ExecutionResult(
                passed=False,
                num_passed=0,
                num_total=len(test_cases),
                syntax_valid=True,
                timed_out=True,
                elapsed_ms=round(elapsed_ms, 2),
                exception_type="TimeoutError",
                exception_msg=f"Execution exceeded {timeout_sec}s limit",
                failed_tests=[
                    {
                        "test_index": 0,
                        "test": "execution timeout",
                        "error_type": "TimeoutError",
                        "error_msg": f"Timed out after {timeout_sec}s",
                    }
                ],
            )

    marker = "__SANDBOX_JSON__"
    parsed: dict[str, Any] | None = None
    for line in proc.stdout.splitlines():
        if marker in line:
            parsed = json.loads(line.split(marker, 1)[1])
            break

    if parsed is None:
        return ExecutionResult(
            passed=False,
            num_passed=0,
            num_total=len(test_cases),
            syntax_valid=False,
            timed_out=False,
            elapsed_ms=round(elapsed_ms, 2),
            exception_type="RunnerError",
            exception_msg=(proc.stderr or proc.stdout or "Sandbox produced no output")[:300],
            failed_tests=[
                {
                    "test_index": 0,
                    "test": "sandbox runner",
                    "error_type": "RunnerError",
                    "error_msg": (proc.stderr or "No JSON result")[:200],
                }
            ],
            stdout=proc.stdout[:500],
            stderr=proc.stderr[:500],
        )

    num_passed = int(parsed["num_passed"])
    num_total = int(parsed["num_total"])
    return ExecutionResult(
        passed=(num_passed == num_total and num_total > 0),
        num_passed=num_passed,
        num_total=num_total,
        syntax_valid=bool(parsed["syntax_valid"]),
        timed_out=False,
        elapsed_ms=round(elapsed_ms, 2),
        exception_type=parsed.get("exception_type"),
        exception_msg=parsed.get("exception_msg"),
        failed_tests=parsed.get("failed_tests", []),
        stdout=proc.stdout[:500],
        stderr=proc.stderr[:500],
    )
