"""Unit tests for ION Base v0.2 source-isolated data pipeline."""

from __future__ import annotations

from pathlib import Path

from ion.data.pipeline_v02 import (
    CleanChunk,
    RawSourceDocument,
    deduplicate_near_duplicates,
    identify_language,
    passes_quality_filter,
    run_v02_pipeline,
    verify_license,
)
from ion.tokenizer import BPETokenizer


def test_license_quality_and_language_id() -> None:
    assert verify_license("CC-BY-SA-4.0") is True
    assert verify_license("PSF-2.0") is True
    assert verify_license("Proprietary-All-Rights-Reserved") is False

    ok, _ = passes_quality_filter("This is a well-formed educational sentence about thermodynamics and energy conservation in physics systems. " * 2, domain="science")
    assert ok is True
    ok_short, reason = passes_quality_filter("too short", domain="general")
    assert ok_short is False and reason == "too_short"

    assert identify_language("def foo(x):\n    y = x + 1\n    return y", domain="programming") == "code"
    assert identify_language("人工知能の研究は物理学と数学の基礎に基づいています。", domain="multilingual") == "ja"
    assert identify_language("La physique est une science fondamentale de la nature et de la matière.", domain="multilingual") == "fr"
    assert identify_language("The fundamental laws of thermodynamics govern heat and energy transfer.", domain="science") == "en"


def test_source_level_isolation_and_near_dedup(tmp_path: Path) -> None:
    # Build multi-paragraph docs across distinct source_groups + 1 near-duplicate + 1 disallowed license
    p1 = (
        "Thermodynamics studies heat, work, temperature, and energy transfer across macroscopic physical systems in equilibrium. "
        "The first law expresses conservation of total internal energy while the second law constrains entropy production in irreversible cycles."
    )
    p2 = (
        "Entropy quantifies microscopic disorder and constrains reversible Carnot heat engine efficiency in closed physical systems. "
        "Statistical mechanics derives these macroscopic thermodynamic laws directly from ensembles of microscopic particle states."
    )
    docs = [
        RawSourceDocument("d1", "src_phys", f"{p1}\n\n{p2}", "wiki:en:Thermo", "CC-BY-SA-4.0", "science"),
        RawSourceDocument("d2", "src_math", "Linear algebra investigates vector spaces, linear maps, eigenvalues, and matrix decompositions over fields. " * 3, "wiki:en:LinAlg", "CC-BY-SA-4.0", "math"),
        RawSourceDocument("d3", "src_chem", "Chemical kinetics measures reaction rates, activation energies, catalysts, and equilibrium constants in solutions. " * 3, "wiki:en:Chem", "CC-BY-SA-4.0", "science"),
        RawSourceDocument("d4", "src_code", "def binary_search(arr, x):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == x:\n            return mid\n    return -1\n", "stdlib:bisect", "PSF-2.0", "programming"),
        RawSourceDocument("d5", "src_bio", "Molecular biology explains DNA replication, transcription into RNA, and protein synthesis on cellular ribosomes. " * 3, "wiki:en:Bio", "CC-BY-SA-4.0", "science"),
        # Near-duplicate of d1 p1 with tiny edit under a different source
        RawSourceDocument("d6", "src_dup", p1.replace("macroscopic", "large-scale"), "wiki:en:Copy", "CC-BY-SA-4.0", "science"),
        # Disallowed license
        RawSourceDocument("d7", "src_bad", "Some proprietary document that must be rejected by license verification checks. " * 3, "bad:src", "GPL-3.0-only", "general"),
    ]

    tok = BPETokenizer(vocab_size=350)
    tok.train([d.text for d in docs[:5]], min_frequency=2)

    prov = run_v02_pipeline(
        docs,
        tokenizer=tok,
        output_dir=tmp_path / "v02_out",
        val_ratio=0.2,
        test_ratio=0.2,
        domain_weights={"science": 0.4, "math": 0.3, "programming": 0.3},
        max_chars_per_chunk=350,
        seed=42,
    )

    assert prov["rejected_disallowed_license"] == 1
    assert prov["source_group_overlap_train_val"] == 0
    assert prov["source_group_overlap_train_test"] == 0
    assert prov["source_group_overlap_val_test"] == 0
    assert prov["deduplication"]["near_duplicates_removed"] >= 1
    assert (tmp_path / "v02_out" / "train.bin").exists()
    assert (tmp_path / "v02_out" / "val.bin").exists()
    assert (tmp_path / "v02_out" / "test.bin").exists()
