# Dataset Card — ION Evolve Task Suite (`DATASET_CARD.md`)

## Overview
The ION Evolve dataset is a deterministic, execution-grounded Python programming benchmark generated independently in [tasks.py](file:///D:/code/llms/ion/ion/evolve/tasks.py). Every task includes an explicit `entry_point`, natural-language specification, canonical reference solution, and deterministic unit tests.

## Splits & Composition
| Split | Total Tasks | Category Breakdown | Difficulties | Purpose |
|---|---:|---|---|---|
| `train_warmup` | 60 | `functions` (15), `boundary_conditions` (9), `code_transformations` (9), `error_handling` (9), `algorithms` (6), `data_structures` (6), `debugging` (6) | `1` (34), `2` (26) | Shared Stage-0 format warmup |
| `train_evolve` | 144 | `functions` (32), `boundary_conditions` (22), `code_transformations` (22), `error_handling` (22), `debugging` (16), `algorithms` (15), `data_structures` (15) | `1` (66), `2` (50), `3` (28) | Controlled training pool (Conditions A–D) |
| `hidden_eval` | 42 | `6` per category across all 7 categories | `1` (14), `2` (14), `3` (14) | Strictly held-out evaluation |
| **Total** | **246** | All 7 categories | `1–3` | — |

## Categories Covered
1. `functions` — Core string, numeric, and list transformations
2. `algorithms` — Searching, sorting/merging, dynamic programming, sliding window, prime/GCD
3. `data_structures` — Stacks, queues, graphs (BFS/DFS/topological sort), tries, LRU, matrices
4. `boundary_conditions` — Empty inputs, singletons, clamping, negative indices, zero division guards
5. `error_handling` — Explicit validation and `ValueError`/`TypeError`/`ZeroDivisionError`/`KeyError`/`IndexError` raising
6. `debugging` — Repairing off-by-one, operator precedence, mutable defaults, aliasing, and loop-bound defects
7. `code_transformations` — Loop-to-comprehension, recursive-to-iterative, nested-to-flat guard refactors

## Provenance & Leakage Controls
- Authored independently in-repo (`License: Project-internal / MIT-compatible synthetic benchmark`).
- Every record computes a deterministic `provenance_hash` over `(entry_point, prompt, reference_solution)`.
- Disjoint `task_id`, `entry_point`, and `provenance_hash` verified programmatically across `train_*` vs. `hidden_eval`.
- Every reference solution is executed and verified (`num_passed == num_total`) inside the isolated `python -I` sandbox prior to training.
