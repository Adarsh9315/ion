# ION v0.3 Capability Improvement Plan (`ION_V03_PLAN.md`)

## 1. Starting State & Baseline Preservation
- **Branch**: `research/ion-v03-capability`
- **Starting Git SHA**: `d31acc4d66b0f8ce0539012f3545d88da570f528` (branched from `research/ion-evolve-exp01`)
- **Preserved Artifacts (Read-Only)**:
  - `master` (`854273e`): ION v0.1 (`checkpoints/ion_base_v01/`, `configs/ion_30m.yaml`, `logs/ion_base_v01_train.jsonl`, `experiments/ion_base_v01_exp01.json`)
  - `research/ion-evolve-exp01` (`d31acc4`): ION Evolve Exp01 (`experiments/evolve_exp01_results.json`) and ION Base v0.2 (`checkpoints/ion_base_v02/seed42/`, `seed1337/`, `tokenizer.json`, `configs/ion_v02_30m.yaml`, `datasets/processed/ion_v02_50m/`, `experiments/ion_base_v02_eval.json`)
- **Baseline Control Model**: `ion-30m-v0.2` (`29,825,536` parameters; `6` layers, `d_model=512`, `n_heads=8`, `d_ff=1664`, `context_length=512`, `vocab_size=16000`, `tie_word_embeddings=true`, `test PPL=64.79`, `train_evolve` readiness `21.53%`).
- **Machine Resources**: RTX 3070 Laptop GPU (`8,192 MB` VRAM), Ryzen 9 5900HX (`32 GB` RAM), `D:` `31.96 GB` free, `C:` `54.52 GB` free.

---

## 2. Repository Inspection Findings (Gaps Identified)
1. **Evaluation Coupling & Granularity (`ion/evolve/eval.py`, `ion/evolve/feedback.py`)**:
   - `evaluate_model_on_tasks` previously computed sampled `Pass@1` and `Pass@3` from the same single `n=3` rollout call rather than independent deterministic passes, and omitted candidate code / per-test pass counts in per-task JSON records.
   - `classify_failure` grouped `ImportError`/`NameError` together and mapped several runtime errors (`IndexError`, `KeyError`, `ZeroDivisionError`) into `boundary_edge_case_failure` without exposing a canonical `{syntax, import, runtime, timeout, logical, empty}` taxonomy.
2. **Decoding Controls (`ion/inference/generator.py`)**:
   - `GenerationConfig` lacks `repetition_penalty` and `no_repeat_ngram_size`, contributing to v0.2's `0.6230` greedy 4-gram repetition rate.
3. **Training Data Mix (`ion_v02_50m`)**:
   - `ion_v02_50m` covers Python (`CodeSearchNet`), math, science, general, reasoning, and 4 non-English languages, but lacks C/C++, Rust, explicit debugging/repair/transformation traces, and stateful data-structure walkthroughs (stacks, queues, linked lists, trees, graphs, hash maps).

---

## 3. Sequential Execution Roadmap & Decision Gates

### Task 1 — Evaluation Correctness (No Training)
- Upgrade `ion/evolve/eval.py` and `ion/evolve/feedback.py` with:
  - Canonical 6-bucket failure classification (`syntax`, `import`, `runtime`, `timeout`, `logical`, `empty`) alongside detailed `failure_category`.
  - Independent, deterministic `Pass@1` (greedy + sampled with independent seed) and `Pass@3` (`n=3` or `n>=3` independent seed) generation passes.
  - Programmatic leakage assertion verifying `hidden_eval` (`42` tasks) never overlaps `train_warmup`, `train_evolve`, or any pretraining corpus JSONL.
  - Full per-task JSON serialization (`eval_v03.py` / `EVALUATION_V03_REPORT.md`).
- Add unit tests in `tests/test_eval_v03.py` and run baseline evaluation on `ION Base v0.2` (`best.pt`) and `v0.2 + Stage-0 warmup`.

### Task 2 — Generation Stability Benchmark (Inference-Only, No Training)
- Add `repetition_penalty` and `no_repeat_ngram_size` to `GenerationConfig` (`ion/inference/generator.py`), tested in `tests/test_ion.py`.
- Benchmark `ION Base v0.2` across all 6 decoding regimes (`greedy`, `T=0.7`, `T=0.8+top_p=0.9`, `T=0.7+top_k=50`, `T=0.7+top_p=0.9+rep_penalty`, `combined sampling + repetition controls`), measuring `4-gram repetition`, `distinct-2`, `completion length`, `syntax validity`, `executable code success`, and `output diversity` → `DECODING_BENCHMARK.md`.

### Task 3 — Programming Corpus v0.3 Pipeline (Gate 1 Before Download/Training)
- Design `ion/data/corpus_v03.py` extending `pipeline_v02` (`source_group` isolation before chunking, license allowlist, SHA-256 + MinHash dedup, quality filtering, language/domain ID) for:
  - Multi-language code: Python, C/C++, Rust (permissive MIT/BSD/Apache/PSF-2.0 sources).
  - Algorithmic, data-structure (stacks, queues, linked lists, trees, graphs, hash maps), debugging, repair, transformation, and multi-step problems.
  - Preserved general, science, math, reasoning, and multilingual coverage.
- **GATE 1**: Report exact source licenses, split stats, and storage/time estimates (`DATASET_V03_CARD.md`) and wait for approval before downloading `100M`–`500M` tokens.

### Task 4 — Controlled Training Budgets (`29.83M` Architecture Control)
- Budgets (executed sequentially; proceed to `250M` / `500M` only if `100M` validates cleanly and compute/thermal limits permit):
  1. `100M` tokens (`~6,104` steps @ `16,384` tok/step; `~33 min` on RTX 3070) — **GATE 2** after `100M` evaluation.
  2. `250M` tokens (`~15,259` steps; `~82 min`).
  3. `500M` tokens (`~30,518` steps; `~165 min`).
- Explicitly track unique corpus tokens vs. repeated exposure (epochs) and evaluate best validation checkpoints.

### Task 5 — ION Evolve v3
- Curriculum training over structured instructions, multi-step solving, stateful examples, debugging/repair, execution feedback, and difficulty pacing across isolated categories (zero leakage with `hidden_eval`).

### Task 6 — Single-Variable Architecture Ablations
- Individual isolated ablations from the `29.83M` control: RoPE (`theta` / rotary baseline vs learned/no-RoPE), RMSNorm (vs LayerNorm), SwiGLU (vs GELU MLP), Weight tying (tied vs untied), Grouped-query attention (`n_kv_heads=2/4` vs `8`), and Longer context (`1024` vs `512` with adjusted micro-batch to stay `< 4 GB` VRAM).
