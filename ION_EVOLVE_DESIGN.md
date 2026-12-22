# ION Evolve Design (`ION_EVOLVE_DESIGN.md`)

## 1. Research Hypothesis
**Hypothesis**: For small (`~30M`-parameter) language models operating under strict compute and memory budgets, training on **execution-grounded failure feedback paired with verified corrections** (ION Evolve) improves held-out task generalization (`Pass@1`, `Pass@k`) and **second-turn failure recovery** compared to:
1. Standard supervised fine-tuning (`A_standard_sft`),
2. Easy-to-hard curriculum SFT (`B_curriculum`), and
3. Rejection-sampled / self-taught verified successes only (`C_success_only`).

## 2. System Architecture
```
[ION v0.1 Base (29.83M)]  (preserved untouched)
          │
          ▼  Stage-0 Format Warmup (60 train_warmup tasks)
  [Shared Warmup Policy]
          │
          ├──► Rollouts on train_evolve (144 tasks x 6 attempts)
          │         │
          │         ▼  Isolated Subprocess Sandbox (python -I, 2.0s timeout)
          │    ┌────┴────────────────────────────┐
          │    ▼                                 ▼
          │  Passing Attempts              Failing Attempts
          │  (Verified by tests)           (Classified by failure_category +
          │                                 secondary diagnostic signals +
          │                                 verified corrected_solution)
          │    │                                 │
          │    ▼                                 ▼
          │  [C: Success-Only]           [D: ION Evolve]
          │
          └──► [A: Standard SFT] & [B: Curriculum SFT] (144 reference solutions)
```

## 3. Core Components
- **Task Generator** ([tasks.py](file:///D:/code/llms/ion/ion/evolve/tasks.py)): `246` deterministic Python programming tasks across 7 categories (`functions`, `algorithms`, `data_structures`, `boundary_conditions`, `error_handling`, `debugging`, `code_transformations`) and 3 difficulty levels (`1, 2, 3`), partitioned into disjoint `train_warmup` (`60`), `train_evolve` (`144`), and `hidden_eval` (`42`).
- **Isolated Execution Sandbox** ([sandbox.py](file:///D:/code/llms/ion/ion/evolve/sandbox.py)): Runs candidate code in `python -I` inside an ephemeral temporary directory with `PYTHONNOUSERSITE=1`, recursion limit `256`, and `2.0s` timeout. Per-test assertions are wrapped independently to capture exact pass counts and tracebacks.
- **Structured Failure Feedback** ([feedback.py](file:///D:/code/llms/ion/ion/evolve/feedback.py)): Records primary failure category (`syntax_error`, `indentation_error`, `wrong_signature_or_missing_entrypoint`, `name_or_import_error`, `type_or_signature_error`, `timeout_or_infinite_loop`, `missing_exception_handling`, `boundary_edge_case_failure`, `partial_logic_failure`, `complete_logic_failure`) alongside non-exclusive `secondary_causes`, failed test details, and a sandbox-verified corrected solution.
- **Completion-Masked Sequence Trainer** ([trainer_seq.py](file:///D:/code/llms/ion/ion/evolve/trainer_seq.py)): Masks prompt tokens and padding with `ignore_index=-100` so gradients focus strictly on target code and failure-correction outputs under BF16 mixed precision.

## 4. Attribution: Prior Work vs. What Is New vs. Unproven
- **Adapted from prior work**:
  - Rejection sampling / verified self-training (STaR / RestEM-style `C_success_only` baseline).
  - Curriculum difficulty ordering (`B_curriculum`).
  - Unbiased `Pass@k` estimator (`1 - C(n-c, k)/C(n, k)` from Chen et al., 2021).
  - Execution-feedback repair prompting (Reflexion / Self-Debug style second-turn conditioning).
- **What is specific to ION Evolve**:
  - Investigating execution-grounded, multi-signal failure-category + correction traces in a **from-scratch 30M-parameter model** trained strictly without external pretrained weights or teacher distillation APIs, paired with controlled compute-matched ablations on consumer 8GB VRAM hardware.
- **What remains unproven prior to full multi-seed validation**:
  - Whether a `30M` model has sufficient capacity to transfer failure-feedback patterns to unseen `hidden_eval` tasks rather than overfitting to the correction template, and whether `D_ion_evolve` outperforms `A_standard_sft` on zero-shot `Pass@1` as well as second-turn failure recovery.
