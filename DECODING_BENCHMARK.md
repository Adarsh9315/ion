# Decoding Benchmark (`DECODING_BENCHMARK.md`)

Evaluation script: [run_v03_eval_and_decoding.py](file:///D:/code/llms/ion/scripts/run_v03_eval_and_decoding.py)  
Raw benchmark output: [decoding_benchmark_v02.json](file:///D:/code/llms/ion/experiments/decoding_benchmark_v02.json)  
Models evaluated (inference-only, zero training modifications):
- **Workload A (Prose & Code Continuation)**: `ION Base v0.2` ([best.pt](file:///D:/code/llms/ion/checkpoints/ion_base_v02/seed42/best.pt)), `12` prompts × `3` draws (`36` generations/regime, `max_new_tokens=96`, `seed=42`).
- **Workload B (Executable Hidden Eval Tasks)**: `v0.2 + Stage-0 Warmup` ([final.pt](file:///D:/code/llms/ion/checkpoints/ion_base_v02/readiness_warmup/final.pt)), all `42` `hidden_eval` tasks (`max_new_tokens=96`, `seed=42`).

---

## 1. Workload A — Prose & Base Code Continuation (`ION Base v0.2`)
| Regime | Mean Tokens | 4-Gram Rep ↓ | Distinct-2 ↑ | Output Diversity ↑ | Base Code Syntax Valid | Latency (ms/prompt) |
|---|---:|---:|---:|---:|---:|---:|
| `1_greedy` | 94.33 | `0.7251` | `0.2235` | `0.3333` | `0.5000` | 99.07 |
| `2_temp_0.7` | 85.08 | `0.1826` | `0.7057` | `1.0000` | `0.5000` | 106.76 |
| `3_temp_0.8_top_p_0.9` | 84.56 | `0.1544` | `0.7389` | `1.0000` | **`0.6667`** | 109.36 |
| `4_temp_0.7_top_k_50` | 86.97 | `0.2543` | `0.6153` | `1.0000` | `0.5000` | 107.47 |
| `5_temp_0.7_top_p_0.9_rep_1.15` | 82.36 | **`0.0348`** | **`0.9106`** | `1.0000` | `0.5000` | 130.44 |
| `6_combined_sampling_rep_controls` | 77.61 | **`0.0000`** | **`0.9195`** | `1.0000` | `0.5833` | 135.83 |

---

## 2. Workload B — Executable Hidden Eval Code Tasks (`v0.2 + Warmup`, 42 Tasks)
| Regime | Mean Tokens | 4-Gram Rep ↓ | Distinct-2 ↑ | Syntax Valid ↑ | Exec Pass@1 | Failure Buckets (`syntax / runtime / logical / timeout`) |
|---|---:|---:|---:|---:|---:|---|
| `1_greedy` | 28.95 | `0.0171` | `0.9221` | `0.7619` | `0.0000` | `10 / 17 / 15 / 0` |
| `2_temp_0.7` | 28.60 | `0.0353` | `0.9171` | **`0.7857`** | `0.0000` | `9 / 24 / 9 / 0` |
| `3_temp_0.8_top_p_0.9` | 29.45 | `0.0389` | `0.9147` | **`0.7857`** | `0.0000` | `9 / 24 / 9 / 0` |
| `4_temp_0.7_top_k_50` | 28.40 | `0.0411` | `0.9132` | `0.7381` | `0.0000` | `11 / 21 / 10 / 0` |
| `5_temp_0.7_top_p_0.9_rep_1.15` | 28.60 | `0.0151` | `0.9386` | `0.6667` | `0.0000` | `14 / 17 / 10 / 1` |
| `6_combined_sampling_rep_controls` | 29.05 | `0.0005` | `0.9515` | `0.5476` | `0.0000` | `19 / 15 / 8 / 0` |

---

## 3. Empirical Conclusions (Inference vs. Training Separation)
1. **Repetition penalty + n-gram blocking solves prose loops purely at inference time**: Moving from `1_greedy` to `5_temp_0.7_top_p_0.9_rep_1.15` cuts 4-gram repetition by **`95.2%`** (`0.7251 → 0.0348`) and raises `distinct-2` from `0.2235` to `0.9106`; `6_combined` (`rep_penalty=1.15, no_repeat_ngram_size=4`) hits **`0.0000`** 4-gram repetition.
2. **Aggressive repetition penalties hurt structured Python syntax**: On executable code tasks, `no_repeat_ngram_size=4` + `rep_penalty=1.15` drops syntax validity from **`78.57%`** (`2_temp_0.7` / `3_temp_0.8_top_p_0.9`) down to **`54.76%`** (`syntax` failures rise `9 → 19`), because Python legitimately repeats indentation, `return`, and loop 4-grams.
3. **Recommended default profiles**:
   - **Prose / general text**: `temperature=0.7, top_p=0.9, repetition_penalty=1.15` (`3.5%` rep, `0.91` distinct-2).
   - **Executable code generation**: `temperature=0.7–0.8, top_p=0.9, repetition_penalty=1.0, no_repeat_ngram_size=0` (`78.57%` syntax validity).
4. **Why executable Pass@1 stays `0.0` on unseen `hidden_eval` regardless of decoding**: Inference tuning cannot supply algorithmic reasoning or unseen API/instruction grounding absent from pretraining — motivating **Task 3–5** (`v0.3` corpus + `100M–500M` training + `ION Evolve v3`).

---

## 4. `ION Base v0.3` (`100M` Control) Decoding Benchmark Comparison
Raw benchmark output: [decoding_benchmark_ion_base_v03_100m.json](file:///D:/code/llms/ion/experiments/decoding_benchmark_ion_base_v03_100m.json).

| Regime | `v0.3 Base` 4-Gram Rep ↓ | `v0.3 Base` Distinct-2 ↑ | `v0.3 Base` Code Syntax | `v0.3 Warmup` Hidden Syntax (`42`) | `v0.3 Warmup` Hidden Exec Pass@1 |
|---|---:|---:|---:|---:|---:|
| `1_greedy` | `0.6982` | `0.2531` | `0.2500` | `0.8571` | **`0.0238` (`1/42`)** |
| `2_temp_0.7` | `0.1971` | `0.6882` | `0.3333` | `0.8571` | **`0.0238` (`1/42`)** |
| `3_temp_0.8_top_p_0.9` | `0.2061` | `0.6805` | `0.4167` | `0.8333` | **`0.0238` (`1/42`)** |
| `4_temp_0.7_top_k_50` | `0.2508` | `0.6135` | `0.3333` | `0.8571` | **`0.0238` (`1/42`)** |
| `5_temp_0.7_top_p_0.9_rep_1.15` | `0.0662` | `0.8621` | **`0.6667`** | **`0.8810`** | `0.0000` (`0/42`) |
| `6_combined_sampling_rep_controls` | **`0.0000`** | **`0.9018`** | `0.5000` | `0.7857` | `0.0000` (`0/42`) |

- Hidden-eval syntax validity improved across all `6` regimes from `v0.2` (`0.5476–0.7857`) to **`v0.3-100m` (`0.7857–0.8810`)**, while `1_greedy`..`4_top_k_50` achieved **`0.0238` (`1/42`)** unseen pass rate (`0.0000` on `v0.2`) and repetition controls again traded off executable code exactness when over-applied (`rep_1.15` dropped exec pass to `0.0`).
