"""Hidden evaluation, Pass@k estimation, failure recovery, and statistical summary."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ion.evolve.feedback import (
    AttemptRecord,
    evaluate_and_record_attempt,
    format_feedback_prompt,
    format_task_prompt,
    reconstruct_candidate,
)
from ion.evolve.sandbox import execute_in_sandbox
from ion.evolve.tasks import CodingTask
from ion.inference import GenerationConfig, IONGenerator


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) Pass@k estimator: 1 - C(n-c, k)/C(n, k)."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def generate_completion_only(
    generator: IONGenerator,
    prompt_text: str,
    config: GenerationConfig,
    stop_markers: tuple[str, ...] = ("<|end|>", "<|feedback|>", "<|task|>"),
) -> tuple[str, int, float]:
    """Generate continuation tokens only (preserving leading indentation on body!)."""
    prompt_ids = generator.tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
    t0 = time.perf_counter()
    full_ids = generator.generate_ids(prompt_ids, config=config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    new_ids = full_ids[len(prompt_ids) :]
    decoded = generator.tokenizer.decode(new_ids, skip_special_tokens=False)
    for m in stop_markers:
        if m in decoded:
            decoded = decoded.split(m, 1)[0]
    for st in generator.tokenizer.special_tokens.as_list():
        decoded = decoded.replace(st, "")
    return decoded.rstrip(), len(new_ids), elapsed_ms


def generate_completions_batch(
    generator: IONGenerator,
    prompt_texts: list[str],
    config: GenerationConfig,
    batch_size: int = 16,
    stop_markers: tuple[str, ...] = ("<|end|>", "<|feedback|>", "<|task|>"),
) -> tuple[list[str], list[int], float]:
    """Batched continuation generation across multiple prompts."""
    if not prompt_texts:
        return [], [], 0.0
    encoded = [generator.tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompt_texts]
    out_texts: list[str] = []
    out_lens: list[int] = []
    t0 = time.perf_counter()

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        full_batch = generator.generate_batch_ids(chunk, config=config)
        for p_ids, f_ids in zip(chunk, full_batch):
            new_ids = f_ids[len(p_ids) :]
            decoded = generator.tokenizer.decode(new_ids, skip_special_tokens=False)
            for m in stop_markers:
                if m in decoded:
                    decoded = decoded.split(m, 1)[0]
            for st in generator.tokenizer.special_tokens.as_list():
                decoded = decoded.replace(st, "")
            out_texts.append(decoded.rstrip())
            out_lens.append(len(new_ids))

    total_ms = (time.perf_counter() - t0) * 1000.0
    return out_texts, out_lens, total_ms


def evaluate_model_on_tasks(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    tasks: list[CodingTask],
    num_samples: int = 3,
    max_new_tokens: int = 96,
    temperature: float = 0.6,
    top_k: int = 30,
    top_p: float = 0.9,
    eval_failure_recovery: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a checkpoint on held-out tasks for Pass@1, Pass@k, latency, and failure recovery."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    gen = IONGenerator.from_checkpoint(checkpoint_path, tokenizer_path)
    greedy_cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, stop_on_eos=True)
    sample_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        do_sample=True,
        stop_on_eos=True,
    )

    greedy_passes = 0
    pass_k_scores: list[float] = []
    pass_1_sample_scores: list[float] = []
    gen_tokens_total = 0

    category_greedy: dict[str, list[int]] = defaultdict(list)
    difficulty_greedy: dict[int, list[int]] = defaultdict(list)
    failure_categories: Counter[str] = Counter()

    prompts = [format_task_prompt(t) for t in tasks]

    # 1. Batched Greedy Pass@1
    greedy_texts, greedy_lens, greedy_total_ms = generate_completions_batch(
        gen, prompts, greedy_cfg, batch_size=16
    )
    gen_tokens_total += sum(greedy_lens)

    # 2. Batched Sampled Pass@k (all tasks * num_samples)
    sample_prompts: list[str] = []
    for p in prompts:
        sample_prompts.extend([p] * num_samples)
    sample_texts, sample_lens, sample_total_ms = generate_completions_batch(
        gen, sample_prompts, sample_cfg, batch_size=16
    )
    gen_tokens_total += sum(sample_lens)

    total_gen_ms = greedy_total_ms + sample_total_ms
    total_attempts = len(tasks) * (1 + num_samples)

    greedy_records: list[AttemptRecord] = []
    failed_indices: list[int] = []
    task_sample_passes: list[int] = []

    for idx, task in enumerate(tasks):
        rec_greedy = evaluate_and_record_attempt(task, greedy_texts[idx])
        greedy_records.append(rec_greedy)
        g_pass = int(rec_greedy.execution_result["passed"])
        greedy_passes += g_pass
        category_greedy[task.category].append(g_pass)
        difficulty_greedy[task.difficulty].append(g_pass)
        if not g_pass:
            failure_categories[rec_greedy.failure_category] += 1
            failed_indices.append(idx)

        c_pass = 0
        base_s = idx * num_samples
        for s_off in range(num_samples):
            code_s = reconstruct_candidate(task, sample_texts[base_s + s_off])
            if execute_in_sandbox(code_s, task.entry_point, task.test_cases).passed:
                c_pass += 1
        task_sample_passes.append(c_pass)
        pass_1_sample_scores.append(estimate_pass_at_k(num_samples, c_pass, 1))
        pass_k_scores.append(estimate_pass_at_k(num_samples, c_pass, min(num_samples, 3)))

    # 3. Batched Failure Recovery (second turn on greedy failures)
    recovery_eligible = len(failed_indices)
    recovery_success = 0
    recovered_map: dict[int, bool] = {}
    if eval_failure_recovery and failed_indices:
        fb_prompts = [format_feedback_prompt(greedy_records[i]) for i in failed_indices]
        rec_texts, _, _ = generate_completions_batch(gen, fb_prompts, greedy_cfg, batch_size=16)
        for i, raw_rec in zip(failed_indices, rec_texts):
            task = tasks[i]
            rec_code = reconstruct_candidate(task, raw_rec)
            ok = execute_in_sandbox(rec_code, task.entry_point, task.test_cases).passed
            recovered_map[i] = ok
            if ok:
                recovery_success += 1

    task_results: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        rec_greedy = greedy_records[idx]
        task_results.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "difficulty": task.difficulty,
                "greedy_passed": bool(rec_greedy.execution_result["passed"]),
                "greedy_failure_category": rec_greedy.failure_category,
                "sample_passes": task_sample_passes[idx],
                "sample_total": num_samples,
                "recovered_on_feedback": recovered_map.get(idx),
            }
        )

    total_time_s = total_gen_ms / 1000.0
    n_tasks = max(1, len(tasks))
    return {
        "num_tasks": len(tasks),
        "greedy_pass_at_1": round(greedy_passes / n_tasks, 4),
        "greedy_passed_count": greedy_passes,
        "sampled_pass_at_1": round(sum(pass_1_sample_scores) / n_tasks, 4),
        f"pass_at_{min(num_samples, 3)}": round(sum(pass_k_scores) / n_tasks, 4),
        "failure_recovery_eligible": recovery_eligible,
        "failure_recovery_success": recovery_success,
        "failure_recovery_rate": round(recovery_success / recovery_eligible, 4) if recovery_eligible > 0 else None,
        "mean_inference_latency_ms": round(total_gen_ms / max(1, total_attempts), 2),
        "inference_tokens_per_sec": round(gen_tokens_total / max(1e-6, total_time_s), 1),
        "by_category_greedy": {
            cat: round(sum(vals) / len(vals), 4) for cat, vals in sorted(category_greedy.items())
        },
        "by_difficulty_greedy": {
            str(diff): round(sum(vals) / len(vals), 4) for diff, vals in sorted(difficulty_greedy.items())
        },
        "failure_category_counts": dict(failure_categories),
        "task_results": task_results,
    }


def summarize_multi_seed(values: list[float]) -> dict[str, float]:
    """Return mean, std, and 95% t/normal confidence interval half-width across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) <= 1:
        return {"mean": round(mean, 4), "std": 0.0, "ci95": 0.0}
    std = float(arr.std(ddof=1))
    # For n=3, t_{0.975, df=2} = 4.303; for n=2, 12.706; general fallback 1.96 for larger n
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(arr), 1.96)
    ci95 = t_crit * std / math.sqrt(len(arr))
    return {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci95, 4)}
