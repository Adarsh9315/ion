"""Hidden evaluation, Pass@k estimation, failure recovery, and statistical summary."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ion.evolve.feedback import (
    AttemptRecord,
    canonical_failure_bucket,
    evaluate_and_record_attempt,
    format_feedback_prompt,
    format_task_prompt,
    reconstruct_candidate,
)
from ion.evolve.sandbox import execute_in_sandbox
from ion.evolve.tasks import CodingTask, verify_no_split_leakage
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


def verify_no_eval_leakage_in_files(
    train_tasks: list[CodingTask],
    eval_tasks: list[CodingTask],
    corpus_jsonl_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Verify hidden_eval tasks do not overlap train tasks or pretraining corpus files."""
    split_res = verify_no_split_leakage(train_tasks, eval_tasks)
    eval_prompts = {t.prompt.strip() for t in eval_tasks}
    eval_solutions = {t.reference_solution.strip() for t in eval_tasks}
    eval_exact_sigs = {t.reference_solution.strip().splitlines()[0].strip() for t in eval_tasks}
    eval_entry_defs = {f"def {t.entry_point}(" for t in eval_tasks}

    corpus_prompt_hits = 0
    corpus_solution_hits = 0
    corpus_exact_sig_hits = 0
    corpus_homonym_def_hits = 0
    checked_files: list[str] = []

    for fp in corpus_jsonl_paths or []:
        if not fp.exists():
            continue
        checked_files.append(str(fp))
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                txt = line
                try:
                    row = json.loads(line)
                    txt = row.get("text") or row.get("prompt") or ""
                except Exception:
                    pass
                for p in eval_prompts:
                    if p in txt:
                        corpus_prompt_hits += 1
                for sol in eval_solutions:
                    if sol in txt:
                        corpus_solution_hits += 1
                for sig in eval_exact_sigs:
                    if sig in txt:
                        corpus_exact_sig_hits += 1
                for hdef in eval_entry_defs:
                    if hdef in txt:
                        corpus_homonym_def_hits += 1

    if corpus_prompt_hits or corpus_solution_hits or corpus_exact_sig_hits:
        raise AssertionError(
            f"Hidden eval leakage found in corpus files! prompt={corpus_prompt_hits}, sol={corpus_solution_hits}, exact_sig={corpus_exact_sig_hits}"
        )

    return {
        **split_res,
        "corpus_files_checked": checked_files,
        "corpus_prompt_hits": corpus_prompt_hits,
        "corpus_solution_hits": corpus_solution_hits,
        "corpus_exact_sig_hits": corpus_exact_sig_hits,
        "corpus_homonym_def_hits": corpus_homonym_def_hits,
        "leak_free": True,
    }


def _set_eval_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_hidden_independent(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    eval_tasks: list[CodingTask],
    sample_config: GenerationConfig | None = None,
    max_new_tokens: int = 112,
    pass3_num_samples: int = 3,
    seed: int = 42,
    batch_size: int = 16,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run independent greedy Pass@1, sampled Pass@1, and sampled Pass@3 evaluation on hidden_eval."""
    if pass3_num_samples < 3:
        raise ValueError(f"pass3_num_samples must be >= 3, got {pass3_num_samples}")

    gen = IONGenerator.from_checkpoint(checkpoint_path, tokenizer_path)
    greedy_cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, stop_on_eos=True)
    if sample_config is None:
        s_cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.0,
            do_sample=True,
            stop_on_eos=True,
        )
    else:
        s_cfg = sample_config

    prompts = [format_task_prompt(t) for t in eval_tasks]

    # 1. Greedy Pass@1 (deterministic)
    _set_eval_seed(seed)
    greedy_texts, greedy_lens, greedy_ms = generate_completions_batch(
        gen, prompts, greedy_cfg, batch_size=batch_size
    )

    # 2. Independent Sampled Pass@1 (dedicated seed = seed + 1000)
    pass1_seed = seed + 1000
    _set_eval_seed(pass1_seed)
    p1_texts, p1_lens, p1_ms = generate_completions_batch(
        gen, prompts, s_cfg, batch_size=batch_size
    )

    # 3. Independent Sampled Pass@3 (dedicated seed = seed + 10000, n = pass3_num_samples)
    pass3_seed = seed + 10000
    _set_eval_seed(pass3_seed)
    p3_prompts: list[str] = []
    for p in prompts:
        p3_prompts.extend([p] * pass3_num_samples)
    p3_texts, p3_lens, p3_ms = generate_completions_batch(
        gen, p3_prompts, s_cfg, batch_size=batch_size
    )

    # Execute and score every candidate in isolated sandbox
    cat_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"greedy": [], "sampled_p1": [], "pass3": []})
    diff_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"greedy": [], "sampled_p1": [], "pass3": []})
    greedy_bucket_counts: Counter[str] = Counter()
    greedy_fine_counts: Counter[str] = Counter()
    sampled_p1_bucket_counts: Counter[str] = Counter()
    per_task: list[dict[str, Any]] = []

    for idx, task in enumerate(eval_tasks):
        # Greedy
        rec_g = evaluate_and_record_attempt(task, greedy_texts[idx])
        g_code = rec_g.model_generated_attempt
        g_exec = rec_g.execution_result
        g_ok = bool(g_exec["passed"])
        from ion.evolve.sandbox import ExecutionResult
        g_res_obj = ExecutionResult(**g_exec)
        g_bucket = canonical_failure_bucket(g_code, g_res_obj)
        greedy_bucket_counts[g_bucket] += 1
        if not g_ok:
            greedy_fine_counts[rec_g.failure_category] += 1

        # Independent Sampled Pass@1
        p1_code = reconstruct_candidate(task, p1_texts[idx])
        p1_res = execute_in_sandbox(p1_code, task.entry_point, task.test_cases)
        p1_ok = bool(p1_res.passed)
        p1_bucket = canonical_failure_bucket(p1_code, p1_res)
        sampled_p1_bucket_counts[p1_bucket] += 1

        # Independent Sampled Pass@3
        p3_pass_count = 0
        p3_buckets: list[str] = []
        base_i = idx * pass3_num_samples
        for s_off in range(pass3_num_samples):
            c_code = reconstruct_candidate(task, p3_texts[base_i + s_off])
            c_res = execute_in_sandbox(c_code, task.entry_point, task.test_cases)
            p3_buckets.append(canonical_failure_bucket(c_code, c_res))
            if c_res.passed:
                p3_pass_count += 1
        p3_score = estimate_pass_at_k(pass3_num_samples, p3_pass_count, 3)

        cat_stats[task.category]["greedy"].append(float(g_ok))
        cat_stats[task.category]["sampled_p1"].append(float(p1_ok))
        cat_stats[task.category]["pass3"].append(p3_score)

        dkey = str(task.difficulty)
        diff_stats[dkey]["greedy"].append(float(g_ok))
        diff_stats[dkey]["sampled_p1"].append(float(p1_ok))
        diff_stats[dkey]["pass3"].append(p3_score)

        per_task.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "difficulty": task.difficulty,
                "entry_point": task.entry_point,
                "greedy": {
                    "passed": g_ok,
                    "num_passed": g_exec["num_passed"],
                    "num_total": g_exec["num_total"],
                    "failure_bucket": g_bucket,
                    "failure_category": rec_g.failure_category,
                    "code": g_code,
                },
                "sampled_pass_at_1": {
                    "passed": p1_ok,
                    "num_passed": p1_res.num_passed,
                    "num_total": p1_res.num_total,
                    "failure_bucket": p1_bucket,
                    "code": p1_code,
                },
                "sampled_pass_at_3": {
                    "num_passed_samples": p3_pass_count,
                    "total_samples": pass3_num_samples,
                    "pass_at_3": round(p3_score, 4),
                    "failure_buckets": p3_buckets,
                },
            }
        )

    n = max(1, len(eval_tasks))
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_sha = "unknown"

    report: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "git_sha": git_sha,
        "num_tasks": len(eval_tasks),
        "seeds": {"base": seed, "sampled_pass_at_1": pass1_seed, "sampled_pass_at_3": pass3_seed},
        "generation_settings": {
            "greedy": greedy_cfg.__dict__,
            "sampled": s_cfg.__dict__,
            "pass3_num_samples": pass3_num_samples,
        },
        "metrics": {
            "greedy_pass_at_1": round(sum(t["greedy"]["passed"] for t in per_task) / n, 4),
            "greedy_passed_count": sum(int(t["greedy"]["passed"]) for t in per_task),
            "independent_sampled_pass_at_1": round(sum(t["sampled_pass_at_1"]["passed"] for t in per_task) / n, 4),
            "independent_sampled_pass_at_1_count": sum(int(t["sampled_pass_at_1"]["passed"]) for t in per_task),
            "independent_pass_at_3": round(sum(t["sampled_pass_at_3"]["pass_at_3"] for t in per_task) / n, 4),
        },
        "by_category": {
            cat: {
                "num_tasks": len(vals["greedy"]),
                "greedy_pass_at_1": round(sum(vals["greedy"]) / len(vals["greedy"]), 4),
                "sampled_pass_at_1": round(sum(vals["sampled_p1"]) / len(vals["sampled_p1"]), 4),
                "pass_at_3": round(sum(vals["pass3"]) / len(vals["pass3"]), 4),
            }
            for cat, vals in sorted(cat_stats.items())
        },
        "by_difficulty": {
            d: {
                "num_tasks": len(vals["greedy"]),
                "greedy_pass_at_1": round(sum(vals["greedy"]) / len(vals["greedy"]), 4),
                "sampled_pass_at_1": round(sum(vals["sampled_p1"]) / len(vals["sampled_p1"]), 4),
                "pass_at_3": round(sum(vals["pass3"]) / len(vals["pass3"]), 4),
            }
            for d, vals in sorted(diff_stats.items())
        },
        "failure_classification": {
            "greedy_buckets": dict(greedy_bucket_counts),
            "greedy_fine_categories": dict(greedy_fine_counts),
            "sampled_pass_at_1_buckets": dict(sampled_p1_bucket_counts),
        },
        "latency_and_throughput": {
            "greedy_total_ms": round(greedy_ms, 1),
            "sampled_p1_total_ms": round(p1_ms, 1),
            "sampled_p3_total_ms": round(p3_ms, 1),
            "total_generated_tokens": sum(greedy_lens) + sum(p1_lens) + sum(p3_lens),
        },
        "per_task_results": per_task,
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
