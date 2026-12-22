# Updated Research Log (`UPDATED_RESEARCH_LOG.md`)

Continuation from [RESEARCH_LOG.md](file:///D:/code/llms/ion/RESEARCH_LOG.md) for Phase 10 (**Foundation Model Improvement**).

---

## Entry 6 — Artifact Reconciliation (Phase 10 Task 1)
- Audited `tasks.py`, `run_evolve_experiments.py`, `evolve_exp01_results.json`, and `evolve_pilot_results.json` against all five Phase 9 markdown documents.
- Reconciled task count discrepancies (`154 -> 246` tasks: `60` `train_warmup`, `144` `train_evolve`, `42` `hidden_eval`), rollout counts (`144 x 6 = 864`), baseline inference latencies (`68.27 ms` base, `53.95 ms` warmup), Condition D mixture math (`11 x 31 + 344 = 685`), and thermal stats (`54°C–83°C`, mean `72.4°C`).

## Entry 7 — Source-Isolated v0.2 Data Pipeline & Tokenizer Baselines (Phase 10 Tasks 2–3)
- Implemented [pipeline_v02.py](file:///D:/code/llms/ion/ion/data/pipeline_v02.py) enforcing `source_group`-level 3-way splitting before chunking, permissive license allowlist, quality filtering, SHA-256 + banded MinHash (`16 x 2`) near-duplicate removal, language identification, and `train`-only domain balancing.
- Verified with [test_pipeline_v02.py](file:///D:/code/llms/ion/tests/test_pipeline_v02.py) (`2 passed`) and [validate_v02_and_tokenizers.py](file:///D:/code/llms/ion/scripts/validate_v02_and_tokenizers.py) on `50` local unchunked sources (`0` cross-split `source_group` overlaps; `544` train / `193` val / `127` test chunks).
- Benchmarked `v01_16k_existing` vs `v02_8k`, `v02_16k`, and `v02_24k`: confirmed `16K` remains the optimal vocabulary budget for `30M` parameters, and verified that `>= 3–5` independent sources per non-English language are required to prevent single-source split omission.
- Estimated `50M`-token resource requirements in [ION_BASE_V02_PLAN.md](file:///D:/code/llms/ion/ION_BASE_V02_PLAN.md): `~204 MB` raw text, `~95.4 MB` `uint16` `.bin`, `~2.04 GB` peak VRAM, `~13.4 min` per epoch at `62.3K tok/s`.

## Entry 8 — 60.38M-Token Corpus, ION Base v0.2 Training & Evolve Readiness Gate (Phase 10 Tasks 4–6)
- After user approval, streamed `59,272` unchunked documents via [prepare_v02_corpus.py](file:///D:/code/llms/ion/scripts/prepare_v02_corpus.py) (`60,377,190` total tokens: `55.60M` train / `2.72M` val / `2.05M` test, `0` cross-split `source_group` overlaps).
- Trained leak-free `16K` BPE tokenizer strictly on `v0.2 train`; confirmed `-7.4%` better compression (`1.715` vs `1.853` tok/word) on held-out `v0.2 test` compared to `v01_16k`.
- Trained `ION Base v0.2` (`29.83M` params, `seed=42`, `3,000` steps = `49.15M` tokens, `16.3m`, `2,042.4 MB` peak VRAM, `50.2K tok/s`): `val_loss` reached `3.8084`; held-out `test.bin` PPL `64.79` (`test - train` gap `+0.1154`, down from `+1.5860` in v0.1). Verified `seed=1337` (`1,000` steps, `val_loss=4.6119`) and `--resume` recovery (`1000 -> 1020`, `val_loss=4.6028`).
- **Task 6 Readiness Gate PASSED**: `v0.2 + Stage-0 Warmup` achieved **`21.53%` (`31/144`)** greedy `Pass@1` on `train_evolve` (inside the `15–25%` target band, up from `4.86%` in v0.1). Full metrics documented in [ION_BASE_V02_RESULTS.md](file:///D:/code/llms/ion/ION_BASE_V02_RESULTS.md).
