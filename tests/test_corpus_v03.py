"""Unit tests for Phase 11 Task 3: v0.3 programming corpus builder, language ID, and leakage sanitizer."""

from __future__ import annotations

from pathlib import Path

from ion.data.corpus_v03 import (
    build_stateful_and_reasoning_programming_docs,
    generate_corpus_quality_report,
    identify_language_v03,
    sanitize_against_eval_tasks,
)
from ion.data.pipeline_v02 import RawSourceDocument, run_v02_pipeline
from ion.evolve import build_task_suite


def test_language_id_v03_python_c_cpp_rust() -> None:
    assert identify_language_v03("def foo(x):\n    return x + 1", domain="programming") == "python"
    assert identify_language_v03("#include <stdio.h>\nint main() { return 0; }", domain="programming") == "c"
    assert identify_language_v03("#include <iostream>\nstd::vector<int> v;", domain="programming") == "cpp"
    assert identify_language_v03("pub fn bfs(adj: &Vec<usize>) {\n    let mut q = vec![];\n}", domain="programming") == "rust"


def test_stateful_docs_and_hidden_eval_sanitization(tmp_path: Path) -> None:
    eval_tasks = build_task_suite(verify_references=False)["hidden_eval"]
    curated = build_stateful_and_reasoning_programming_docs()
    assert len(curated) >= 10

    # Inject intentional hidden_eval leakage into synthetic raw list and verify removal
    leaked = RawSourceDocument(
        doc_id="leak_0",
        source_group="leak_src",
        text=eval_tasks[0].reference_solution,
        source="bad",
        license="MIT",
        domain="programming",
    )
    sanitized, stats = sanitize_against_eval_tasks(curated + [leaked], eval_tasks)
    assert stats["solution_match"] == 1
    assert len(sanitized) == len(curated)

    prov = run_v02_pipeline(sanitized, tokenizer=None, output_dir=tmp_path / "v03_dry", val_ratio=0.15, test_ratio=0.15, seed=42)
    assert prov["source_group_overlap_train_val"] == 0
    assert prov["source_group_overlap_train_test"] == 0
    qrep = generate_corpus_quality_report(tmp_path / "v03_dry")
    assert "train" in qrep["split_quality_details"]
    assert set(["python", "c", "cpp", "rust"]).issubset(
        set(qrep["split_quality_details"]["train"]["languages"])
        | set(qrep["split_quality_details"]["val"]["languages"])
        | set(qrep["split_quality_details"]["test"]["languages"])
    )
