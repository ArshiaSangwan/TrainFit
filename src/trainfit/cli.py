"""Small command-line surface for staging, isolated measurements, tuning and verification."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import Candidate, load_config
from .data import prepare
from .results import atomic_json, environment
from .runner import run_trial
from .search import tune, verify


def main() -> int:
    parser = argparse.ArgumentParser(description="TrainFit: fixed-workload configuration search")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Record local environment; allocates no GPU job")
    inspect.add_argument("--output", type=Path, required=True)
    prep = commands.add_parser(
        "prepare", help="Stage immutable Hub model and deterministic data on CPU"
    )
    prep.add_argument("--config", required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--sequences", type=int, default=512)
    prep.add_argument("--cache-model", action="store_true")
    for name in ("benchmark", "tune"):
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--timeout", type=float, default=900, help="Seconds per fresh worker")
        budget = p.add_mutually_exclusive_group(required=name == "tune")
        budget.add_argument(
            "--memory-budget-gb", type=float, help="Decimal GB = 1,000,000,000 bytes"
        )
        budget.add_argument(
            "--memory-budget-gib", type=float, help="Binary GiB = 1,073,741,824 bytes"
        )
        if name == "benchmark":
            p.add_argument("--microbatch", type=int, default=1)
            p.add_argument(
                "--warmup-steps", type=int, help="Override only for a separate smoke workload"
            )
            p.add_argument(
                "--timed-steps", type=int, help="Override only for a separate smoke workload"
            )
            p.add_argument("--checkpointing", action="store_true")
            p.add_argument(
                "--profile",
                action="store_true",
                help="Extra diagnostic update after timing; never ranked",
            )
        else:
            p.add_argument("--top-k", type=int, default=3)
            p.add_argument("--promotion-steps", type=int, default=10)
            p.add_argument(
                "--promotion-policy",
                choices=["top-k", "margin", "horizon"],
                default="top-k",
                help="Top-k, 3%%/3-MAD shortlist, or adaptive horizon-aware probing",
            )
            p.add_argument(
                "--horizon-updates", type=int, help="Remaining optimizer updates for horizon search"
            )
            p.add_argument(
                "--no-early-budget-rejection",
                action="store_false",
                dest="early_budget_rejection",
                default=True,
                help="Ablation: complete timing even when startup memory exceeds the budget",
            )
    p = commands.add_parser(
        "verify", help="Independent fresh run of recommendation; never mutates search evidence"
    )
    p.add_argument("--recommendation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--tolerance", type=float, default=0.20)
    p.add_argument(
        "--correctness-evidence",
        type=Path,
        required=True,
        help="Require a passing, identity-matched target gradient check",
    )
    args = parser.parse_args()
    if args.command == "inspect":
        result = environment()
        atomic_json(args.output, result)
    elif args.command == "prepare":
        workload, _ = load_config(args.config)
        result = prepare(workload, args.output, args.sequences, args.cache_model)
    elif args.command == "verify":
        result = verify(
            args.recommendation,
            args.output,
            args.timeout,
            args.tolerance,
            args.correctness_evidence,
        )
    else:
        workload, candidates = load_config(args.config)
        budget = (
            int(args.memory_budget_gib * 2**30)
            if args.memory_budget_gib is not None
            else int(args.memory_budget_gb * 10**9)
            if args.memory_budget_gb is not None
            else None
        )
        if budget is not None and budget <= 0:
            parser.error("Memory budget must be positive")
        if args.timeout <= 0:
            parser.error("Timeout must be positive")
        if args.command == "benchmark":
            overrides = {
                k: getattr(args, k)
                for k in ("warmup_steps", "timed_steps")
                if getattr(args, k) is not None
            }
            workload = replace(workload, **overrides)
            result = run_trial(
                workload,
                Candidate(args.microbatch, args.checkpointing),
                args.output,
                budget,
                args.timeout,
                args.profile,
            )
        else:
            if args.promotion_policy == "horizon":
                if args.horizon_updates is None or args.horizon_updates < 1:
                    parser.error("Horizon search requires a positive --horizon-updates")
            elif args.horizon_updates is not None:
                parser.error("--horizon-updates requires --promotion-policy horizon")
            result = tune(
                workload,
                candidates,
                budget,
                args.output,
                args.timeout,
                args.top_k,
                args.promotion_steps,
                args.early_budget_rejection,
                args.promotion_policy,
                horizon_updates=args.horizon_updates,
            )
    print(json.dumps(result, indent=2))
    accepted = {"verified"} if args.command == "verify" else {"ok", "not_verified", "verified"}
    return 0 if result.get("status", "ok") in accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
