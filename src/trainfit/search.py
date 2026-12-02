"""Measured profile shortlist, conservative reserved-memory feasibility, fresh verification."""

import csv
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from .config import Candidate, Workload, digest
from .horizon import propose_probe
from .results import atomic_json, atomic_yaml, file_hash
from .runner import run_trial, source_identity


def feasible(result: dict, budget_bytes: int) -> bool:
    peak = result.get("guard_peak_reserved_bytes")
    return (
        result.get("status") == "ok"
        and not result.get("diagnostic_only")
        and isinstance(peak, int)
        and 0 < peak <= budget_bytes
        and isinstance(result.get("median_update_seconds"), (int, float))
        and 0 < result["median_update_seconds"] < float("inf")
        and result.get("workload", {}).get("device") == "cuda"
    )


def comparison_key(result: dict) -> str:
    env = result["environment"]
    return digest(
        {
            "workload": result["workload_evidence_id"],
            "gpu": [env["gpu_name"], env["gpu_total_bytes"], env.get("gpu_capability")],
            "software": env["software"],
            "source": env["source_sha256"],
            "cuda_runtime": env["cuda_runtime"],
            "cuda_environment": env["cuda_environment"],
            "execution_settings": env.get("execution_settings"),
        }
    )


def rank(results: list[dict], budget_bytes: int) -> list[dict]:
    admitted = [r for r in results if feasible(r, budget_bytes)]
    if len({comparison_key(r) for r in admitted}) > 1:
        raise ValueError(
            "Refusing to rank different workloads, hardware, data, software or starting weights"
        )
    return sorted(admitted, key=lambda r: r["median_update_seconds"])


def break_even(
    tuning_seconds: float, baseline_seconds: float, selected_seconds: float
) -> int | None:
    savings = baseline_seconds - selected_seconds
    return math.ceil(tuning_seconds / savings) if savings > 0 else None


def export_table(results: list[dict], output: Path):
    fields = [
        "trial_id",
        "status",
        "microbatch",
        "accumulation",
        "checkpointing",
        "median_update_ms",
        "mad_ms",
        "useful_tokens_per_second",
        "peak_allocated_gib",
        "peak_reserved_gib",
        "guard_reserved_gib",
        "evidence_path",
    ]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in results:

            def scaled(key, scale, r=r):
                return r[key] / scale if r.get(key) is not None else None

            writer.writerow(
                {
                    "trial_id": r["trial_id"],
                    "status": r["status"],
                    "microbatch": r["candidate"]["microbatch_size"],
                    "accumulation": r.get("gradient_accumulation_steps"),
                    "checkpointing": r["candidate"]["checkpointing"],
                    "median_update_ms": scaled("median_update_seconds", 0.001),
                    "mad_ms": scaled("update_seconds_mad", 0.001),
                    "useful_tokens_per_second": r.get("useful_tokens_per_second"),
                    "peak_allocated_gib": scaled("peak_allocated_bytes", 2**30),
                    "peak_reserved_gib": scaled("peak_reserved_bytes", 2**30),
                    "guard_reserved_gib": scaled("guard_peak_reserved_bytes", 2**30),
                    "evidence_path": r["evidence_path"],
                }
            )


def plot_results(results: list[dict], output: Path, budget: int):
    measured = [
        r
        for r in results
        if r.get("status") in {"ok", "budget_exceeded"}
        and r.get("guard_peak_reserved_bytes")
        and r.get("useful_tokens_per_second") is not None
        and not r.get("diagnostic_only")
    ]
    if not measured:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    for r in measured:
        ax.scatter(
            r["guard_peak_reserved_bytes"] / 2**30,
            r["useful_tokens_per_second"],
            marker="s" if r["candidate"]["checkpointing"] else "o",
        )
        ax.annotate(
            r["trial_id"],
            (r["guard_peak_reserved_bytes"] / 2**30, r["useful_tokens_per_second"]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.axvline(budget / 2**30, color="grey", linestyle="--", label="Allocator budget")
    ax.set(
        xlabel="Max startup/timed peak reserved (GiB)",
        ylabel="Useful next-token targets / second",
        title="Actual CUDA trials: fixed workload; square = checkpoint on",
    )
    ax.legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def promotion_candidates(ranked: list[dict], top_k: int, policy: str) -> list[dict]:
    """Predeclared heuristic margin, not a statistical confidence interval."""
    if policy not in {"top-k", "margin"}:
        raise ValueError("promotion_policy must be top-k or margin")
    if not ranked:
        return []
    selected = ranked[:top_k]
    default = next((r for r in ranked if r["candidate"] == asdict(Candidate(1, False))), None)
    if default and default not in selected:
        selected.append(default)
    if policy == "margin":
        best = ranked[0]
        upper = best["median_update_seconds"] * 1.03 + 3 * best.get("update_seconds_mad", 0)
        selected = [
            r
            for r in selected
            if r["median_update_seconds"] - 3 * r.get("update_seconds_mad", 0) <= upper
        ]
    return selected


def tune(
    workload: Workload,
    candidates: list[Candidate],
    budget: int,
    output: Path,
    timeout: float = 900,
    top_k: int = 3,
    promotion_steps: int = 10,
    early_budget_rejection: bool = True,
    promotion_policy: str = "top-k",
    deadline_epoch: float | None = None,
    horizon_updates: int | None = None,
) -> dict:
    if (
        workload.device != "cuda"
        or budget <= 0
        or top_k < 1
        or promotion_steps < workload.timed_steps
        or promotion_policy not in {"top-k", "margin", "horizon"}
    ):
        raise ValueError(
            "Tuning requires CUDA, a positive budget/top-k and promotion_steps >= timed_steps"
        )
    adaptive = promotion_policy == "horizon"
    if adaptive and (type(horizon_updates) is not int or horizon_updates < 1):
        raise ValueError("Horizon search requires a positive integer horizon_updates")
    if not adaptive and horizon_updates is not None:
        raise ValueError("horizon_updates applies only to horizon search")
    output.mkdir(parents=True, exist_ok=True)
    spec = {
        "workload": asdict(workload),
        "candidates": [asdict(c) for c in candidates],
        "budget_bytes": budget,
        "top_k": top_k,
        "promotion_steps": promotion_steps,
        "early_budget_rejection": early_budget_rejection,
        "promotion_policy": promotion_policy,
        "source_identity": source_identity(),
    }
    if adaptive:
        spec["horizon_updates"] = horizon_updates
    spec_path = output / "search-config.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Search configuration/source changed: choose a new output directory")
    atomic_json(spec_path, spec)
    start = time.perf_counter()
    longer = replace(workload, timed_steps=promotion_steps)
    screened, promoted, measured = [], [], []

    def trial(w, c, phase):
        return run_trial(
            w,
            c,
            output / f"{phase}-{c.name}",
            budget,
            timeout,
            stop_on_budget_excess=early_budget_rejection,
            reuse_oom=True,
            deadline_epoch=deadline_epoch,
        )

    if adaptive:
        remaining, decisions = list(candidates), []
        while True:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                candidate, decision = None, {"reason": "time_limit"}
            else:
                candidate, decision = propose_probe(
                    remaining, measured, rank(measured, budget), longer, budget, horizon_updates
                )
            decisions.append(decision)
            atomic_json(output / "probe-decisions.json", decisions)
            if candidate is None:
                break
            remaining.remove(candidate)
            measured.append(trial(longer, candidate, "probe"))
    else:
        screened = [trial(workload, c, "screen") for c in candidates]
        promoted = promotion_candidates(rank(screened, budget), top_k, promotion_policy)
        measured = [trial(longer, Candidate(**r["candidate"]), "promote") for r in promoted]
    ranked = rank(measured, budget)
    wall = time.perf_counter() - start
    all_results = screened + measured
    # Sum persisted parent durations so resumed searches do not undercount earlier trial costs.
    worker_wall = sum(r["parent_wall_seconds"] for r in all_results)
    rules = {
        "top-k": "top-k plus default",
        "margin": "Retain top-k/default only when median - 3*MAD <= best_median*1.03 + 3*best_MAD; heuristic, not a confidence interval",
        "horizon": "Probe positive projected training savings net of profiling cost",
    }
    summary = {
        "status": "not_verified" if ranked else "no_feasible_candidate",
        "screened_trial_ids": [r["trial_id"] for r in screened],
        "ranking_trial_ids": [r["trial_id"] for r in ranked],
        "this_invocation_wall_seconds": wall,
        "cumulative_trial_wall_seconds": worker_wall,
        "cold_data_staging_included": False,
        "memory_budget_bytes": budget,
        "early_budget_rejection": early_budget_rejection,
        "promotion_policy": promotion_policy,
        "promotion_rule": rules[promotion_policy],
        "promoted_count": len(promoted),
        "early_budget_rejection_count": sum(
            r.get("budget_rejection_phase") == "after_warmup" for r in all_results
        ),
        "screening_is_reference_grid": not adaptive,
        "exhaustive_long_reference": "pending; screen grid is shorter than promotions",
    }
    if adaptive:
        summary.update(
            horizon_updates=horizon_updates,
            probe_trial_ids=[r["trial_id"] for r in measured],
            unmeasured_candidates=[asdict(c) for c in remaining],
            stop_reason=decisions[-1]["reason"],
            exhaustive_long_reference=False,
        )
        if not ranked and summary["stop_reason"] == "time_limit":
            summary["status"] = "time_limit"
    baseline = next((r for r in ranked if r["candidate"] == asdict(Candidate(1, False))), None)
    if ranked:
        best = ranked[0]
        summary.update(
            selected_trial=best["trial_id"],
            baseline_trial=baseline["trial_id"] if baseline else None,
            speedup=baseline["median_update_seconds"] / best["median_update_seconds"]
            if baseline
            else None,
            break_even_updates=break_even(
                worker_wall, baseline["median_update_seconds"], best["median_update_seconds"]
            )
            if baseline
            else None,
            uncertainty_note="Preliminary: per-update variation is not run-to-run confidence. Fresh repeats required.",
        )
        recommendation = {
            "schema_version": 1,
            "status": "not_verified",
            "workload": asdict(longer),
            "candidate": best["candidate"],
            "gradient_accumulation_steps": best["gradient_accumulation_steps"],
            "memory_budget_bytes": budget,
            "selected_result": best,
            "screening_evidence": [r["evidence_path"] for r in screened],
            "ranking_evidence": [r["evidence_path"] for r in ranked],
            "summary": summary,
        }
        atomic_yaml(output / "recommendation.yaml", recommendation)
    atomic_json(output / "summary.json", summary)
    export_table(all_results, output / "results.csv")
    plot_results(measured if adaptive else screened, output / "memory-throughput.png", budget)
    return summary


def numerical_acceptance(check: dict, w: Workload, c: Candidate, result: dict) -> dict:
    """Bind a sampled numerical gate to the workload, environment and exact candidate."""
    checked_workload = check.get("workload_config", {})
    mismatches = [
        key
        for key, value in asdict(w).items()
        if key not in {"warmup_steps", "timed_steps", "headroom_gib", "data_path"}
        and checked_workload.get(key) != value
    ]
    for name, observed, expected in (
        (
            "data_sha256",
            check.get("data_sha256"),
            result.get("data_manifest", {}).get("sha256"),
        ),
        (
            "initial_weights_sha256",
            check.get("initial_weights_sha256"),
            result.get("model", {}).get("initial_weights_sha256"),
        ),
        (
            "source_sha256",
            check.get("environment", {}).get("source_sha256"),
            result.get("environment", {}).get("source_sha256"),
        ),
    ):
        if not observed or observed != expected:
            mismatches.append(name)
    for name in (
        "gpu_name",
        "gpu_total_bytes",
        "gpu_capability",
        "software",
        "cuda_runtime",
        "cuda_environment",
    ):
        observed = check.get("environment", {}).get(name)
        if observed is None or observed != result.get("environment", {}).get(name):
            mismatches.append(f"environment.{name}")
    candidate_covered = any(
        row.get("microbatch") == c.microbatch_size
        and row.get("checkpointing") is c.checkpointing
        and row.get("passed") is True
        for row in check.get("rows", [])
    )
    checked_settings = check.get("environment", {}).get("execution_settings")
    measured_settings = result.get("environment", {}).get("execution_settings")
    settings_binding = "legacy_unrecorded"
    if checked_settings is not None or measured_settings is not None:
        settings_binding = "matched" if checked_settings == measured_settings else "mismatched"
        if settings_binding != "matched":
            mismatches.append("environment.execution_settings")
    return {
        "status": "passed"
        if check.get("status") == "passed" and not mismatches and candidate_covered
        else "failed",
        "reported_status": check.get("status"),
        "identity_mismatches": mismatches,
        "candidate_covered": candidate_covered,
        "execution_settings_binding": settings_binding,
        "scope": "Sampled gradients/loss/checkpoint recomputation; not convergence or generalization",
    }


def verify(
    recommendation_path: Path,
    output: Path,
    timeout: float = 900,
    tolerance: float = 0.20,
    correctness_evidence: Path | None = None,
    deadline_epoch: float | None = None,
) -> dict:
    if not 0 <= tolerance < 1:
        raise ValueError("Verification tolerance must lie in [0,1)")
    if output.exists():
        raise FileExistsError("Verification requires a new directory and a fresh worker")
    rec = yaml.safe_load(recommendation_path.read_text())
    w, c = Workload(**rec["workload"]), Candidate(**rec["candidate"])
    result = run_trial(
        w, c, output, rec["memory_budget_bytes"], timeout, deadline_epoch=deadline_epoch
    )
    best = rec["selected_result"]
    matched = feasible(result, rec["memory_budget_bytes"]) and comparison_key(
        result
    ) == comparison_key(best)
    drift = (
        abs(result["median_update_seconds"] / best["median_update_seconds"] - 1)
        if matched
        else None
    )
    performance_passed = matched and drift <= tolerance
    correctness = {"status": "not_provided"}
    if correctness_evidence is not None:
        import json

        check = json.loads(correctness_evidence.read_text())
        correctness = numerical_acceptance(check, w, c, result)
        correctness.update(
            evidence=str(correctness_evidence.resolve()), sha256=file_hash(correctness_evidence)
        )
    passed = (
        performance_passed
        and correctness["status"] == "passed"
        and correctness.get("execution_settings_binding") == "matched"
    )
    validation = {
        "status": "verified" if passed else "not_verified",
        "relative_median_drift": drift,
        "tolerance": tolerance,
        "performance_memory_verified": performance_passed,
        "correctness": correctness,
        "scope": "performance, memory and sampled numerical gate"
        if correctness_evidence
        else "performance and memory only",
        "independent_result_path": result["evidence_path"],
        "recommendation_path": str(recommendation_path.resolve()),
        "note": "Independent result; original search evidence preserved.",
    }
    atomic_json(output / "verification.json", validation)
    validated = dict(rec, status=validation["status"], verification=validation)
    atomic_yaml(output / "recommendation.yaml", validated)
    return validation
