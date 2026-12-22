# ION Research Log (`RESEARCH_LOG.md`)

Chronological engineering and research record for Phase 9 (`research/ion-evolve-exp01`).

---

## Entry 1 — Baseline Preservation & Audit
- Committed ION v0.1 baseline on `master` (`854273e`) and branched `research/ion-evolve-exp01`.
- Ran [audit_baseline.py](file:///D:/code/llms/ion/scripts/audit_baseline.py) against untouched v0.1 artifacts and documented findings in [BASELINE_AUDIT.md](file:///D:/code/llms/ion/BASELINE_AUDIT.md).
- Key discoveries: `47/47` validation sources overlapped with training sources due to pre-split chunking; `11.83` effective epochs yielded a `+1.586` train-val loss gap; `93.72%` vocab utilization; `62.3K tok/s` training throughput; bit-exact checkpoint reproducibility (`0.0` logit diff).

## Entry 2 — Execution-Grounded Infrastructure & Pilot v1
- Built [tasks.py](file:///D:/code/llms/ion/ion/evolve/tasks.py), isolated `python -I` [sandbox.py](file:///D:/code/llms/ion/ion/evolve/sandbox.py), multi-signal [feedback.py](file:///D:/code/llms/ion/ion/evolve/feedback.py), completion-masked [trainer_seq.py](file:///D:/code/llms/ion/ion/evolve/trainer_seq.py), and [eval.py](file:///D:/code/llms/ion/ion/evolve/eval.py).
- Added KV-cached incremental decoding (`forward_with_cache`) to [transformer.py](file:///D:/code/llms/ion/ion/model/transformer.py) and [generator.py](file:///D:/code/llms/ion/ion/inference/generator.py).
- **Pilot v1 finding** (`task-177`): Prompting up to `<|solution|>\n` caused `103/112` (`92%`) rollout failures to be `wrong_signature_or_missing_entrypoint`, because the 30M model emitted memorized training function names instead of copying unseen `snake_case` names from prose.

## Entry 3 — Prompt Refactor & Pilot v2
- Switched task/correction prompts to HumanEval-style signature completion (`<|solution|>\ndef <entry_point>(...):\n`) and verified all 154 initial tasks in sandbox.
- **Pilot v2 finding** (`task-245`): Eliminated `wrong_signature_or_missing_entrypoint` (`0` occurrences) and revealed genuine code failures across `240` rollouts (`name_or_import_error`: `131`, `complete_logic_failure`: `30`, `partial_logic_failure`: `29`, `boundary_edge_case_failure`: `17`, `syntax_error`: `15`, `missing_exception_handling`: `11`, `indentation_error`: `6`, `type_or_signature_error`: `1`). However, `60` warmup steps overfit (`loss=0.0384`) and produced `0/240` passing rollouts on the first 60 evolve tasks (`B_curriculum` solved `1/14` unseen tasks = `7.14%`, `C` was skipped with `0` examples, and `D` trained on `150` failure-correction traces).

## Entry 4 — Compositional Task Expansion & Batched Decoding
- Expanded `train_warmup` (`28 -> 60`) and `train_evolve` (`84 -> 144`) with parameterized compositional variations while keeping all `42` `hidden_eval` tasks untouched and verified disjoint (`246` total verified tasks).
- Added left-padded batched KV-cached decoding (`generate_batch_ids`) with explicit RoPE `position_ids`, lifting inference throughput **~9x** from `93 tok/s` to **`841.7 tok/s`** and cutting evaluation latency from `~586 ms` to `~39–62 ms` per attempt.
- Balanced Condition D (`1:1` upsampling of verified successes alongside categorized failure-correction traces) so direct `<|solution|>` generation is not starved by longer failure traces.

## Entry 5 — Full 3-Seed Experiment (`exp01`)
- Executed [run_evolve_experiments.py](file:///D:/code/llms/ion/scripts/run_evolve_experiments.py) across seeds `42, 1337, 2026` (`12m 54s` total).
- Recorded full results in [evolve_exp01_results.json](file:///D:/code/llms/ion/experiments/evolve_exp01_results.json) and [RESULTS.md](file:///D:/code/llms/ion/RESULTS.md).
- Conclusion: Pipeline, sandbox isolation, failure taxonomy, and multi-seed evaluation are validated and reproducible; however, `467K`-token pretraining is below the threshold required for `C` or `D` to separate meaningfully from `A` on unseen tasks. Scaling pretraining data is required before larger ION Evolve sweeps.
