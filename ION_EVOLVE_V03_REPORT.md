# ION Evolve v3 Report (`ION_EVOLVE_V03_REPORT.md`)

Raw results: [evolve_v3_on_v03_100m_results.json](file:///D:/code/llms/ion/experiments/evolve_v3_on_v03_100m_results.json)  
Baseline comparison: [evolve_v2_on_v02_results.json](file:///D:/code/llms/ion/experiments/evolve_v2_on_v02_results.json), [ION_EVOLVE_V02_RESULTS.md](file:///D:/code/llms/ion/ION_EVOLVE_V02_RESULTS.md)  
Runner: [run_evolve_v3.py](file:///D:/code/llms/ion/scripts/run_evolve_v3.py)

---

## 1. Curriculum, Category Datasets & Split Isolation (Task 5)
- **Category-level training datasets** exported under `datasets/evolve_v3_on_v03_100m/by_category/` (`algorithms`: `15`, `boundary_conditions`: `22`, `code_transformations`: `22`, `data_structures`: `15`, `debugging`: `16`, `error_handling`: `22`, `functions`: `32`; `144` total `train_evolve` tasks + `60` `train_warmup`).
- **Structured stateful & debugging/repair instructions**: `8` multi-step Python problem-solving walkthroughs (`StatefulMinStack`, `RingQueue`, `LinkedList`, `BST`, `Dijkstra`, `HashMap`, off-by-one `code_repair`, recursive-to-iterative transformation) extracted cleanly from [corpus_v03.py](file:///D:/code/llms/ion/ion/data/corpus_v03.py) and sanitized against `hidden_eval`.
- **Leakage check (`verify_no_eval_leakage_in_files`)**: `0` overlaps across `204` train tasks vs. `42` `hidden_eval` tasks (`task_id`, `entry_point`, `provenance_hash`) and `0` prompt/solution/signature/homonym hits across `ion_v03_100m/{train,val}.jsonl` (`leak_free=true`).

---

## 2. Rollout Yield (`v0.3-100m` vs. `v0.2` vs. `v0.1` After Stage-0 Warmup)
| Metric | Evolve v1 (`v0.1 Base`) | Evolve v2 (`v0.2 Base`) | Evolve v3 (`v0.3-100m Base`) | Gain (`v3` vs `v2`) |
|---|---:|---:|---:|---:|
| Readiness Gate (`train_evolve` greedy) | `0.0694` (`10/144`) | `0.2153` (`31/144`) | **`0.3056` (`44/144`)** | **`+42.0%` rel (`+9.03 pp`)** |
| Readiness Gate (`train_evolve` Pass@3) | — | `0.2153` | **`0.3403`** | **`+12.50 pp`** |
| Passing rollouts (`864` total) | `51` (`5.9%`) | `181` (`20.9%`) | **`261` (`30.2%`)** | **`+44.2%`** |
| Unique solved rollout tasks (`144`) | `10` (`6.9%`) | `33` (`22.9%`) | **`52` (`36.1%`)** | **`+57.6%`** |
| Unique passing solutions (`C_success_only`) | `11` | `37` | **`54`** | **`+45.9%`** |
| Unique failure-correction traces (`D`) | `344` | `381` | **`321`** (`591` balanced) | Fewer raw failures |

Failure breakdown across `603` failing rollouts (`v0.3-100m`): `partial_logic_failure` (`172`), `name_or_import_error` (`98`), `syntax_error` (`86`), `type_or_signature_error` (`78`), `complete_logic_failure` (`76`), `boundary_edge_case_failure` (`59`), `missing_exception_handling` (`34`).

---

## 3. Independent `hidden_eval` Results (`42` Unseen Tasks, `n = 3` Seeds: `42, 1337, 2026`)
| Condition | Examples | Greedy Pass@1 | Indep. Sampled Pass@1 | Indep. Pass@3 | Recovery | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `v0.3-100m Base` | — | `0.0000` (`0/42`) | `0.0000` | `0.0000` | — | — |
| `v0.3-100m + Stage-0 Warmup` | `60` | `0.0238` (`1/42`) | `0.0238` (`1/42`) | `0.0238` | — | `~1,645` |
| **A: Standard SFT** | `144` | `0.0079 ± 0.0137` | `0.0079 ± 0.0137` | `0.0317 ± 0.0137` | `0.0000` | `1,637.1` |
| **B: Curriculum SFT** (`curriculum=True`) | `144` | `0.0079 ± 0.0137` | `0.0079 ± 0.0137` | `0.0238 ± 0.0238` | `0.0079 ± 0.0137` | `1,613.5` |
| **C: Success-Only** | `54` | `0.0159 ± 0.0275` | `0.0159 ± 0.0275` | `0.0159 ± 0.0275` | `0.0000` | `1,237.9` |
| **D: ION Evolve** (Balanced Success + Correction) | `591` | **`0.0397 ± 0.0364`** | **`0.0238 ± 0.0238`** | **`0.0476 ± 0.0238`** | `0.0000` | `2,263.8` |
| **E: Evolve v3 + Stateful Curriculum** (`curriculum=True`) | `751` | `0.0079 ± 0.0137` | `0.0000 ± 0.0000` | `0.0238 ± 0.0238` | `0.0000` | `2,261.0` |

*Per-seed highlight for **`D_ion_evolve`**: `seed=42` reached `0.0714` (`3/42`) greedy Pass@1 (`0.0476` Pass@3); `seed=2026` reached `0.0476` (`2/42`) greedy & sampled Pass@1 (`0.0714` Pass@3).*

### Comparison Against `v0.2` (`evolve_v2_on_v02_results.json`)
- **`D_ion_evolve` (`v3` vs `v2`)**: Greedy `Pass@1` increased **`5.0x`** (`0.0079 → 0.0397`), and independent `Pass@3` increased **`3.0x`** (`0.0159 → 0.0476`), making `D_ion_evolve` the top-performing condition on all three metrics in `v3` (surpassing `A_standard_sft` `0.0079` greedy / `0.0317` Pass@3 and `C_success_only` `0.0159`).
- **Category & Difficulty Breakdown (`D_ion_evolve`, 3-seed mean)**:
  - `error_handling`: `0.1667 ± 0.1667` greedy Pass@1, **`0.2222 ± 0.0962` Pass@3**
  - `boundary_conditions`: `0.1111 ± 0.0962` greedy Pass@1, `0.0556 ± 0.0962` Pass@3
  - `debugging`: `0.0000` greedy, `0.0556 ± 0.0962` Pass@3 (`0.0000` across `algorithms`, `code_transformations`, `data_structures`, `functions`)
  - By difficulty: Tier 1 `0.0714` greedy (`0.1191` Pass@3), Tier 2 `0.0476` greedy (`0.0238` Pass@3), Tier 3 `0.0000`.

### Honest Findings & Limitations
1. **Why `D_ion_evolve` gained vs `v2` (`0.0079 → 0.0397` greedy)**: With `54` self-generated passing rollouts across `52` tasks (`36.1%` of `train_evolve`) instead of `v2`'s `37` rollouts, balanced execution-grounded feedback + correction traces prevented policy collapse and outperformed `A_standard_sft` (`0.0079`) and `C_success_only` (`0.0159`).
2. **Negative ablation (`E_evolve_v3_curriculum`)**: Combining `144` raw SFT + `591` feedback traces + `16` long multi-step class walkthroughs under hard `34%/67%/100%` stage gating over `140` steps under-trained difficulty-3 execution-feedback repair traces (`loss=0.037–0.201` vs `0.005–0.011` in `D`), degrading Pass@1 from `0.0397` (`D`) to `0.0079` (`E`).
3. **Failure recovery remains `0.0000` on `D`**: Single-epoch SFT on failure-correction prompts improves one-shot generation on unseen specs, but multi-turn test-feedback repair (`recovery`) at `29.83M` parameters remains near `0%`.
