# ION Evolve v2 on ION Base v0.2 (`ION_EVOLVE_V02_RESULTS.md`)

Raw results: [evolve_v2_on_v02_results.json](file:///D:/code/llms/ion/experiments/evolve_v2_on_v02_results.json)  
Runner: [run_evolve_v2.py](file:///D:/code/llms/ion/scripts/run_evolve_v2.py)

---

## 1. Rollout Yield (`v0.2` vs. `v0.1` Stage-0 Warmup)
| Metric | ION Evolve v1 (`v0.1 Base`) | ION Evolve v2 (`v0.2 Base`) | Change |
|---|---:|---:|---|
| Passing rollouts (`864` total) | `51` (`5.9%`) | **`181`** (`20.9%`) | **`3.55x`** |
| Unique solved `train_evolve` tasks (`144`) | `10` (`6.9%`) | **`33`** (`22.9%`) | **`3.30x`** |
| Unique passing solutions (`C_success_only`) | `11` | **`37`** | **`3.36x`** |
| Unique failure-correction traces (`D`) | `344` | **`381`** | `+10.8%` |

---

## 2. Independent `hidden_eval` (`42` Unseen Tasks, `n = 3` Seeds: `42, 1337, 2026`)
| Condition | Greedy Pass@1 | Indep. Sampled Pass@1 | Indep. Pass@3 | Recovery | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| `v0.2 Base` / `Stage-0 Warmup` | `0.0000` | `0.0000` | `0.0000` | — | — |
| **A: Standard SFT** (`144` ref) | **`0.0238 ± 0.0000`** | **`0.0238 ± 0.0000`** | **`0.0238 ± 0.0000`** | `0.0000` | `1,660.6` |
| **B: Curriculum SFT** (`144` ref) | **`0.0238 ± 0.0000`** | **`0.0238 ± 0.0000`** | **`0.0238 ± 0.0000`** | **`0.0081 ± 0.0141`** | `1,637.0` |
| **C: Success-Only** (`37` ex) | `0.0000 ± 0.0000` | `0.0079 ± 0.0137` | `0.0000 ± 0.0000` | `0.0000` | `1,246.2` |
| **D: ION Evolve** (`751` ex) | `0.0079 ± 0.0137` | **`0.0238 ± 0.0238`** | `0.0159 ± 0.0137` | `0.0000` | `2,291.0` |

### Key Takeaways
1. Upgrading from `v0.1` (`467K` tokens) to `v0.2` (`55.6M` tokens) lifted every condition off the `v0.1` floor: `A` and `B` solved `1/42` (`2.38%`) unseen task on **all 3 seeds**, and `D_ion_evolve` reached `0.0238` sampled `Pass@1` (`2/42 = 4.76%` on `seed=1337`) and `0.0159` `Pass@3`, outperforming `C_success_only` (`0.0000` greedy / `0.0000` Pass@3).
2. However, `D_ion_evolve` still trails `A`/`B` on greedy `Pass@1` (`0.0079` vs `0.0238`) because `A`/`B` see canonical solutions for all `144` tasks, whereas `D` only sees `37` self-generated solutions + `381` failure-correction traces (`train_loss` drops to `~0.007–0.020` on the `751` traces).
3. To break past the `~2.4%` unseen `hidden_eval` ceiling, `ION Base v0.3` requires the **Task 3 programming-focused `100M+`-token corpus** (multi-language code, debugging, repair, stateful data structures) + **Task 5 structured curriculum**.
