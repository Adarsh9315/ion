# ION Evolve Experiment Results (`RESULTS.md`)

Raw multi-seed data: [evolve_exp01_results.json](file:///D:/code/llms/ion/experiments/evolve_exp01_results.json)  
Pilot data: [evolve_pilot_results.json](file:///D:/code/llms/ion/experiments/evolve_pilot_results.json)

---

## 1. Experimental Setup Summary
- **Model**: `ion-30m-v0.1` (`29,825,536` parameters, `16,000` BPE vocab, `context_length=512`, `BF16` mixed precision on RTX 3070 Laptop GPU).
- **Split Isolation**: Verified `0` overlap in `task_id`, `entry_point`, and `provenance_hash` across `204` training tasks (`60` `train_warmup` + `144` `train_evolve`) and `42` `hidden_eval` tasks.
- **Seeds**: `42, 1337, 2026` (`n = 3` per condition, `140` optimizer steps, `micro_batch_size=8`, `gradient_accumulation_steps=2`).
- **Stage-0 Warmup Rollouts (`864` attempts = `144` tasks × `6` attempts)**:
  - Passed rollouts: **`51 / 864`** (`10 / 144` unique tasks; `11` unique deduplicated solutions).
  - Failed rollouts: **`813 / 864`** across 9 distinct failure categories (`name_or_import_error`: `280`, `partial_logic_failure`: `258`, `syntax_error`: `72`, `missing_exception_handling`: `65`, `boundary_edge_case_failure`: `64`, `complete_logic_failure`: `56`, `indentation_error`: `12`, `type_or_signature_error`: `5`, `timeout_or_infinite_loop`: `1`).

---

## 2. Hidden Evaluation Results (`42` Unseen Tasks, Mean ± Std, 95% CI)

### Baselines (Single Run)
| Model | Greedy Pass@1 | Sampled Pass@1 | Pass@3 | Failure Recovery | Inference Latency |
|---|---:|---:|---:|---:|---:|
| `ION v0.1 Base` (untouched) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/42`) | `68.27 ms` (`1,046.8 tok/s`) |
| `Shared Stage-0 Warmup` | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/42`) | `53.95 ms` (`685.7 tok/s`) |

### Controlled Conditions (`n = 3` Seeds)
| Condition | Examples | Greedy Pass@1 (Mean ± Std [95% CI]) | Sampled Pass@1 | Pass@3 | Failure Recovery |
|---|---:|---:|---:|---:|---:|
| **A: Standard SFT** | 144 | `0.0079 ± 0.0137 [±0.0341]` | `0.0079 ± 0.0137` | `0.0079 ± 0.0137` | `0.0081 ± 0.0141` |
| **B: Curriculum SFT** | 144 | `0.0000 ± 0.0000 [±0.0000]` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` |
| **C: Success-Only** | 11 | `0.0000 ± 0.0000 [±0.0000]` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` |
| **D: ION Evolve** | 685* | `0.0079 ± 0.0137 [±0.0341]` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` |

*\*Condition D combines the `11` unique verified passing rollouts repeated `31x` (`341` examples) with `344` unique categorized failure-feedback + verified correction traces (`685` total).*

### Per-Seed Solved Tasks (`hidden_eval`)
- `A_standard_sft` (`seed=2026`): `ion_task_105_require_non_negative` (greedy Pass@1) + `ion_task_021_interleave_lists` (recovered on feedback). Seeds `42` and `1337`: `0/42`.
- `D_ion_evolve` (`seed=1337`): `ion_task_021_interleave_lists` (greedy Pass@1). Seeds `42` and `2026`: `0/42`.
- `B_curriculum` and `C_success_only`: `0/42` across all 3 seeds.

---

## 3. Compute, Memory & Latency Telemetry (`n = 3` Seeds)
| Condition | Train Tokens (Mean ± Std) | Train Time (s) | Peak VRAM (MB) | Mean Inference Latency (ms/attempt) |
|---|---:|---:|---:|---:|
| **A: Standard SFT** | `343,911 ± 1,243` | `11.44 ± 0.48` | `1,648.4 ± 1.4` | `62.43 ± 6.15` |
| **B: Curriculum SFT** | `314,917 ± 1,764` | `11.05 ± 0.05` | `1,628.0 ± 29.8` | `58.39 ± 0.63` |
| **C: Success-Only** | `299,295 ± 968` | `11.44 ± 0.69` | `1,242.8 ± 0.0` | `38.76 ± 5.77` |
| **D: ION Evolve** | `494,038 ± 5,988` | `14.50 ± 0.15` | `2,181.3 ± 3.7` | `58.32 ± 2.19` |

All runs remained safely within the RTX 3070 `8GB` VRAM limit (`<= 2.18 GB` peak) and thermal guard (`54°C–83°C`, mean `72.4°C` across logged steps).

---

## 4. Failure Profile & Limitations
1. **Floor-effect / No statistically significant winner**: Confidence intervals (`±0.0341`) overlap zero across all 4 conditions (`A` and `D` each solved `1/42` greedy task on 1 of 3 seeds).
2. **Dominant error modes on unseen tasks**: Across all conditions, `name_or_import_error` (`10–24 / 42`), `syntax_error` (`3–22 / 42`), and `partial_logic_failure` (`2–8 / 42`) dominated. Inspecting completions shows the `30M` model—pretrained on only `467K` tokens (`PPL=110.27`)—frequently inserts variable names memorized from training tasks rather than binding the unseen function's parameter names.
3. **Self-rollout bottleneck for Condition C**: With only `11` unique verified passing rollouts (`10/144` tasks), `C_success_only` memorized those 11 solutions (`final_train_loss = 0.0000–0.0027`) and showed zero generalization.
4. **Sequence-length cost of Condition D**: Including `<|attempt|>` + `<|feedback|>` increased tokens/step by `~44%` (`494K` vs `344K` tokens over 140 steps) and peak VRAM by `~32%` (`2.18 GB` vs `1.65 GB`).

---

## 5. Recommendation: Should ION Evolve Receive a Larger Experiment?
**Yes, conditionally — after scaling ION Base pretraining first.**
- **Do NOT scale ION Evolve on top of the `467K`-token v0.1 base checkpoint**: A base model with `0%` zero-shot competence and `~45%` variable-binding `NameError` rate lacks the syntactic/semantic foundation required for execution-grounded self-improvement (`C` starves on 11 rollouts, and `D` cannot demonstrate measurable failure-recovery gains).
- **Recommended next step**: Pretrain `ION-30M` on `50M–200M` tokens of cleanly split permissive code + STEM data (fixing the chunk-level leakage identified in [BASELINE_AUDIT.md](file:///D:/code/llms/ion/BASELINE_AUDIT.md)) until `shared_warmup` achieves `>= 15–25%` Pass@1 on `train_evolve`, then re-run this exact compute-matched `A/B/C/D` protocol.
