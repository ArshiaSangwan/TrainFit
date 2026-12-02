#!/usr/bin/env python3
"""Longer exhaustive reference; manual policy predeclared before measurement."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from trainfit.config import Candidate, load_config
from trainfit.results import atomic_json, file_hash
from trainfit.runner import run_trial, source_identity
from trainfit.search import export_table, plot_results, rank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--memory-budget-gb", type=float, default=20)
    p.add_argument("--timed-steps", type=int, default=10)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument(
        "--stop-epoch", type=float, help="Absolute study deadline, preserving recovery reserve"
    )
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--manual-only",
        action="store_true",
        help="Independent predeclared subset; never called an exhaustive oracle",
    )
    p.add_argument(
        "--early-budget-rejection",
        action="store_true",
        help="Strong constrained reference: skip timed windows after an over-budget warmup",
    )
    args = p.parse_args()
    w, candidates = load_config(args.config)
    w = replace(
        w, timed_steps=args.timed_steps, **({"seed": args.seed} if args.seed is not None else {})
    )
    budget = int(args.memory_budget_gb * 1e9)
    if budget <= 0 or args.timeout <= 0:
        p.error("Positive memory budget and timeout required")
    args.output.mkdir(parents=True, exist_ok=True)
    manual = [
        asdict(c)
        for c in (
            Candidate(1, False),
            Candidate(w.effective_sequences // 2, False),
            Candidate(w.effective_sequences, False),
            Candidate(w.effective_sequences, True),
        )
        if c in candidates
    ]
    if args.manual_only:
        candidates = [c for c in candidates if asdict(c) in manual]
    protocol = {
        "workload": asdict(w),
        "candidates": [asdict(c) for c in candidates],
        "manual_candidates": manual,
        "memory_budget_bytes": budget,
        "early_budget_rejection": args.early_budget_rejection,
        "manual_only": args.manual_only,
        "timeout_seconds": args.timeout,
        "controller_sha256": file_hash(__file__),
        "manual_policy": "Fixed subset independently executed"
        if args.manual_only
        else "Predeclared subset replayed on this reference grid; subset cost is sum of actual trial wall times.",
        "source_identity": source_identity(),
        "data_file_sha256": file_hash(w.data_path),
    }
    p = args.output / "protocol.json"
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError("Reference protocol/source/data changed; use a new directory")
    atomic_json(p, protocol)
    start = time.perf_counter()
    results = []
    for c in candidates:
        trial = args.output / f"{'manual' if args.manual_only else 'reference'}-{c.name}"
        result = run_trial(
            w,
            c,
            trial,
            budget,
            args.timeout,
            reuse_oom=True,
            stop_on_budget_excess=args.early_budget_rejection,
            deadline_epoch=args.stop_epoch,
        )
        results.append(result)
        export_table(results, args.output / "results.csv")
    ranked = rank(results, budget)
    manual_ranked = [r for r in ranked if r["candidate"] in manual]
    atomic_json(
        args.output / "summary.json",
        {
            "status": "ok" if ranked else "no_feasible_candidate",
            "best_result": ranked[0] if ranked else None,
            "manual_best_result": manual_ranked[0] if manual_ranked else None,
            "manual_sum_trial_wall_seconds": sum(
                r["parent_wall_seconds"] for r in results if r["candidate"] in manual
            ),
            "exhaustive_wall_seconds": sum(r["parent_wall_seconds"] for r in results),
            "this_invocation_wall_seconds": time.perf_counter() - start,
            "ranking_trial_ids": [r["trial_id"] for r in ranked],
            "manual_note": "Independent execution of the fixed subset; no human-time claim"
            if args.manual_only
            else "Policy replay on the predeclared measured subset, not an additional independent search allocation.",
            "independent_manual_execution": args.manual_only,
            "complete_reference_grid": not args.manual_only
            and all(r["status"] in {"ok", "budget_exceeded", "oom"} for r in results),
        },
    )
    plot_results(results, args.output / "memory-throughput.png", budget)
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
