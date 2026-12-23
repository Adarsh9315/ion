# Evaluation v0.3 Report (`EVALUATION_V03_REPORT.md`)

Evaluation harness: [eval.py](file:///D:/code/llms/ion/ion/evolve/eval.py), [feedback.py](file:///D:/code/llms/ion/ion/evolve/feedback.py), [run_v03_eval_and_decoding.py](file:///D:/code/llms/ion/scripts/run_v03_eval_and_decoding.py)  
Unit tests: [test_eval_v03.py](file:///D:/code/llms/ion/tests/test_eval_v03.py) (`13 passed in 26.89s`)

---

## 1. Evaluation Correctness Upgrades (Task 1)
1. **Independent `Pass@1` & `Pass@3` generation**: `evaluate_hidden_independent` executes three separate, deterministically seeded passes (`greedy` @ `seed`, `sampled_pass_at_1` @ `seed+1000`, `sampled_pass_at_3` @ `seed+10000` with `n >= 3` samples).
2. **Canonical 6-bucket + fine-grained failure taxonomy**: Maps every sandbox outcome to `{passed, empty, syntax, import, runtime, timeout, logical}` while preserving fine-grained causes (`partial_logic_failure`, `name_or_import_error`, etc.).
3. **Full per-task JSON traceability**: Saves candidate code, test pass counts (`num_passed / num_total`), failure bucket, Git SHA, seeds, and generation config for all `42` `hidden_eval` tasks.
4. **Anti-leakage audit (`verify_no_eval_leakage_in_files`)**:
   - Verified `0` overlap in `task_id`, `entry_point`, and `provenance_hash` across `204` training tasks and `42` `hidden_eval` tasks.
   - Verified `0` exact prompt, `0` exact solution, and `0` exact full-signature hits across `ion_v02_50m/train.jsonl` (`112,592` chunks) and `val.jsonl` (`3,861` chunks).
   - Identified `2` unrelated homonym `def rotate_right(` snippets (linked-list `ListNode` and AVL tree rotation) in `train.jsonl`; v0.3 corpus pipeline will additionally strip even homonym `def <entry_point>(` matches.

---

## 2. Baseline Measurements on All `42` Hidden Evaluation Tasks (v0.2 Control)
Raw per-task files: [eval_v03_v02_base.json](file:///D:/code/llms/ion/experiments/eval_v03_v02_base.json) and [eval_v03_v02_warmup.json](file:///D:/code/llms/ion/experiments/eval_v03_v02_warmup.json).

| Model | Greedy Pass@1 | Indep. Sampled Pass@1 | Indep. Pass@3 | Failure Buckets (Greedy: `syntax / import / runtime / timeout / logical`) |
|---|---:|---:|---:|---|
| `ION Base v0.2` (`seed42/best.pt`) | `0.0000` (`0/42`) | `0.0000` (`0/42`) | `0.0000` | `0 / 0 / 42 / 0 / 0` |
| `v0.2 + Stage-0 Warmup` | `0.0000` (`0/42`) | `0.0000` (`0/42`) | `0.0000` | `9 / 0 / 17 / 0 / 16` |

### Category Breakdown (`v0.2 + Stage-0 Warmup` on `hidden_eval`)
All `7` categories (`algorithms`, `boundary_conditions`, `code_transformations`, `data_structures`, `debugging`, `error_handling`, `functions`; `6` tasks each) scored `0.0000` on `hidden_eval`, contrasting with `21.53%` (`31/144`) on `train_evolve`:
- Fine failure counts (greedy): `name_or_import_error` (`10`), `syntax_error` (`9`), `partial_logic_failure` (`8`), `complete_logic_failure` (`7`), `type_or_signature_error` (`4`), `missing_exception_handling` (`3`), `boundary_edge_case_failure` (`1`).
- **Diagnosis**: `v0.2 + Stage-0 Warmup` solved `31/144` `train_evolve` tasks that shared parameterized patterns with `train_warmup`, but failed to generalize to novel `hidden_eval` specifications because `v0.2` pretraining (`55.6M` tokens) lacked structured algorithmic/instructional programming diversity and sufficient token scale (`100M–500M`).

---

## 3. Independent Hidden Evaluation — `ION Base v0.3` (`100M` Control)
Raw per-task files: [ion_base_v03_100m_hidden_base.json](file:///D:/code/llms/ion/experiments/ion_base_v03_100m_hidden_base.json) and [ion_base_v03_100m_hidden_warmup.json](file:///D:/code/llms/ion/experiments/ion_base_v03_100m_hidden_warmup.json).

| Model | `train_evolve` Readiness (`144`) | `hidden_eval` Greedy Pass@1 | `hidden_eval` Sampled Pass@1 | `hidden_eval` Pass@3 | Greedy Failure Buckets (`syntax / runtime / logical / passed`) |
|---|---:|---:|---:|---:|---|
| `ION Base v0.3-100m` | `0.0000` (`0/144`) | `0.0000` (`0/42`) | `0.0000` (`0/42`) | `0.0000` | `30 / 2 / 10 / 0` |
| `v0.3-100m + Stage-0 Warmup` | **`0.3056` (`44/144`)** | **`0.0238` (`1/42`)** | **`0.0238` (`1/42`)** | **`0.0238`** | **`6 / 15 / 20 / 1`** |
| `v0.2 + Stage-0 Warmup` (baseline) | `0.2153` (`31/144`) | `0.0000` (`0/42`) | `0.0000` (`0/42`) | `0.0000` | `9 / 17 / 16 / 0` |

- **Leakage check on `ion_v03_100m/{train,val}.jsonl`**: `0` prompt, `0` solution, `0` signature, and `0` homonym `def <entry_point>(` matches (`leak_free=true`).
- **Pretraining shift (`100M` v0.3 vs `50M` v0.2)**: `v0.3-100m` solved **`44/144` (`30.56%`)** greedy (`0.3403` Pass@3) vs `31/144` (`21.53%`) on `v0.2`, reduced `hidden_eval` warmup syntax errors (`9 → 6`), and solved `1/42` unseen `hidden_eval` task (`error_handling = 0.1667`) even prior to ION Evolve v3.
