#!/usr/bin/env python3
"""Accelerate feasibility recovery at fixed effective batch and fixed checkpoint mode."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from accelerate import find_executable_batch_size

from trainfit.config import Candidate, load_config
from trainfit.results import atomic_json, file_hash
from trainfit.runner import run_trial, source_identity
from trainfit.search import rank


def recover(effective_sequences: int, attempt):
    """Use Accelerate's supported reducer to visit only divisors of the fixed batch."""
    sizes = [b for b in range(effective_sequences, 0, -1) if effective_sequences % b == 0]
    index = 0

    def reduce_size():
        nonlocal index
        index += 1
        return sizes[index] if index < len(sizes) else 0

    return find_executable_batch_size(
        attempt, starting_batch_size=sizes[0], reduce_batch_size_fn=reduce_size
    )()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-budget-gb", type=float, required=True)
    parser.add_argument("--timed-steps", type=int, default=10)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--stop-epoch", type=float, help="Absolute study deadline, preserving recovery reserve"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--checkpointing",
        action="store_true",
        help="Also support the strong fixed-checkpoint-on feasibility baseline",
    )
    modes.add_argument(
        "--both-checkpoint-modes",
        action="store_true",
        help="Independently recover off then on, and compare the two feasible seeds",
    )
    args = parser.parse_args()
    w, _ = load_config(args.config)
    w = replace(
        w, timed_steps=args.timed_steps, **({"seed": args.seed} if args.seed is not None else {})
    )
    budget = int(args.memory_budget_gb * 1e9)
    if budget <= 0 or args.timeout <= 0:
        parser.error("Positive memory budget and timeout required")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "workload": asdict(w),
        "budget_bytes": budget,
        "early_budget_rejection": True,
        "checkpointing": args.checkpointing,
        "both_checkpoint_modes": args.both_checkpoint_modes,
        "timeout_seconds": args.timeout,
        "controller_sha256": file_hash(__file__),
        "source_identity": source_identity(),
        "data_file_sha256": file_hash(w.data_path),
    }
    p = args.output / "protocol.json"
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError("Recovery protocol/source/data changed; use a new directory")
    atomic_json(p, protocol)
    results = []
    start = time.perf_counter()

    checkpointing = args.checkpointing

    def attempt(batch_size):
        c = Candidate(batch_size, checkpointing)
        base = (
            args.output / ("on" if checkpointing else "off")
            if args.both_checkpoint_modes
            else args.output
        )
        base.mkdir(exist_ok=True)
        suffix = f"-ckpt{int(checkpointing)}" if args.both_checkpoint_modes else ""
        # Mirrors identify a trial by its directory name, including checkpoint mode.
        trial = base / f"recovery-b{batch_size}{suffix}"
        result = run_trial(
            w,
            c,
            trial,
            budget,
            args.timeout,
            stop_on_budget_excess=True,
            reuse_oom=True,
            deadline_epoch=args.stop_epoch,
        )
        results.append(result)
        if result["status"] in {"oom", "budget_exceeded"}:
            # Adapter signal only: original worker preserves actual status and exception.
            raise RuntimeError(
                "CUDA out of memory. Recovery signal for recorded infeasible worker."
            )
        if result["status"] != "ok":
            raise RuntimeError(f"Non-memory worker failure: {result.get('error')}")
        return result

    seeds = []
    for checkpointing in [False, True] if args.both_checkpoint_modes else [args.checkpointing]:
        mode_start = len(results)
        try:
            seeds.append(recover(w.effective_sequences, attempt))
        except RuntimeError:
            attempted = results[mode_start:]
            if (
                not attempted
                or attempted[-1]["candidate"]["microbatch_size"] != 1
                or any(r["status"] not in {"oom", "budget_exceeded"} for r in attempted)
            ):
                raise
    ordered = rank(seeds, budget)
    selected = ordered[0] if ordered else None
    atomic_json(
        args.output / "summary.json",
        {
            "method": "accelerate.find_executable_batch_size 1.12.0; divisor-preserving reducer",
            "checkpointing": args.checkpointing,
            "both_checkpoint_modes": args.both_checkpoint_modes,
            "early_budget_rejection": True,
            "workload": asdict(w),
            "status": "ok" if selected else "no_feasible_candidate",
            "selected_result": selected,
            "ranking_results": ordered,
            "trial_evidence": [r["evidence_path"] for r in results],
            "wall_seconds": sum(r["parent_wall_seconds"] for r in results),
            "this_invocation_wall_seconds": time.perf_counter() - start,
            "note": "Feasibility objective, not timing. Budget excess triggers recovery separately from real CUDA OOM.",
        },
    )
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
