#!/usr/bin/env python3
"""Replay course policies against completed, independently audited reference traces."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import yaml
from research_evaluation import choose_horizon_variant, random_probe_order
from review_final_block import review

from trainfit.config import Candidate, Workload
from trainfit.results import atomic_json, file_hash
from trainfit.runner import source_identity
from trainfit.search import rank


def observe(order, trials):
    seen = set()
    for candidate in order:
        if candidate in seen:
            raise ValueError(f"Policy requested a repeated candidate {candidate.name}")
        seen.add(candidate)
        yield trials[candidate]


def horizon_trace(candidates, trials, workload, budget, updates, ablation=None):
    remaining, observed = list(candidates), []
    while remaining:
        choice, _ = choose_horizon_variant(
            remaining, observed, workload, budget, updates, ablation or "full"
        )
        if choice is None:
            break
        remaining.remove(choice)
        observed.append(trials[choice])
    return observed


def outcome(records, valid, budget):
    ranked = rank(records, budget)
    best = Candidate(**ranked[0]["candidate"]) if ranked else None
    measured_time = valid.get(best)
    return {
        "probes": [Candidate(**r["candidate"]).name for r in records],
        "attempt_statuses": dict(Counter(r["status"] for r in records)),
        "search_seconds": sum(r["parent_wall_seconds"] for r in records),
        "candidate": best.name if best else None,
        "status": "reference_accepted"
        if measured_time is not None
        else ("numerically_rejected" if best else "no_feasible_candidate"),
        "reference_seconds_per_update": measured_time,
        "regret_percent": 100 * (measured_time / min(valid.values()) - 1)
        if measured_time is not None
        else None,
    }


def random_time_outcome(order, trials, valid, budget, cap, launch_minimum):
    records = []
    remaining = cap
    cutoff_candidate = None
    cutoff_seconds = 0.0
    for candidate in order:
        if remaining < launch_minimum:
            break
        trial = trials[candidate]
        cost = trial["parent_wall_seconds"]
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError(f"Missing process cost for {candidate.name}")
        if cost > remaining:
            cutoff_candidate = candidate.name
            cutoff_seconds = remaining
            break
        remaining -= cost
        records.append(trial)
    result = outcome(records, valid, budget)
    return result | {
        "search_seconds": min(cap, result["search_seconds"] + cutoff_seconds),
        "completed_process_seconds": result["search_seconds"],
        "cutoff_candidate": cutoff_candidate,
        "cutoff_process_seconds": cutoff_seconds,
    }


def successive_halving(root, methods, protocol, candidates, long_trials, valid, budget):
    """Use a true short window followed by independent measured long restarts."""
    short_method = next((r for r in methods if r["method"] == "top-k"), None)
    if short_method is None or short_method["status"] != "verified":
        return None
    search = root / Path(short_method["attempt_directory"]).name / "search"
    short_paths = sorted(search.glob("screen-*/result.json"))
    short = [json.loads(path.read_text()) for path in short_paths]
    if (
        protocol["workload"]["timed_steps"] != 3
        or protocol["long_timed_steps"] != 10
        or len(short) != len(candidates)
        or {Candidate(**row["candidate"]) for row in short} != set(candidates)
        or any(row["workload"]["timed_steps"] != 3 for row in short)
    ):
        return None
    promoted = rank(short, budget)[: math.ceil(len(candidates) / 2)]
    long = [long_trials[Candidate(**row["candidate"])] for row in promoted]
    first_cost = sum(row["parent_wall_seconds"] for row in short)
    second = outcome(long, valid, budget)
    return {
        "scope": "Two-rung sequential successive halving replay using separate measured 3-update screens and 10-update restarts. Both process costs are charged. No live controller or new verification time is measured.",
        "eta": 2,
        "short_attempts": len(short),
        "long_attempts": len(long),
        "short_search_seconds": first_cost,
        "short_trials_sha256": {
            str(path.relative_to(root)): file_hash(path) for path in short_paths
        },
        "total_search_seconds": first_cost + second["search_seconds"],
        "long_rung": second,
    }


def replay(root, spec):
    block, reference = review(root)
    protocol = block["protocol"]
    if (
        not block["oracle_complete"]
        or not reference
        or protocol["source_identity"] != source_identity()
    ):
        raise ValueError(f"Replay requires a complete matching reference for {root.name}")
    methods = json.loads((root / "methods.json").read_text())
    reference_method = next(method for method in methods if method["method"] == "reference")
    grid = root / Path(reference_method["attempt_directory"]).name / "grid"
    candidates = [Candidate(**row) for row in protocol["candidates"]]
    trials = {}
    for path in grid.glob("*/result.json"):
        row = json.loads(path.read_text())
        candidate = Candidate(**row["candidate"])
        if candidate in trials:
            raise ValueError(f"Duplicate reference trial {candidate.name}")
        trials[candidate] = row
    if set(trials) != set(candidates):
        raise ValueError("Replay grid does not cover every legal pair")
    budget = protocol["budget_bytes"]
    workload = Workload(**(protocol["workload"] | {"timed_steps": protocol["long_timed_steps"]}))
    valid = {Candidate(**row["candidate"]): row["median_update_seconds"] for row in reference}

    random, time_caps = {}, {}
    for anchor in (True, False):
        strategy = "shared_anchor" if anchor else "unrestricted"
        random[strategy] = {}
        time_caps[strategy] = {}
        seeds = range(spec["random_seed_first"], spec["random_seed_last"] + 1)
        for count in spec["random_probe_counts"]:
            k = len(candidates) if count == "all" else count
            outcomes = [
                {"seed": seed}
                | outcome(
                    list(
                        observe(
                            random_probe_order(candidates, seed, shared_anchor=anchor)[:k], trials
                        )
                    ),
                    valid,
                    budget,
                )
                for seed in seeds
            ]
            random[strategy][str(count)] = {
                "outcomes": outcomes,
                "median_search_seconds": statistics.median(r["search_seconds"] for r in outcomes),
                "exact_reference_matches": sum(
                    r["candidate"] == block["oracle_candidate"] for r in outcomes
                ),
                "accepted_outcomes": sum(r["status"] == "reference_accepted" for r in outcomes),
            }
        for cap in spec.get("random_time_caps_seconds", []):
            outcomes = [
                {"seed": seed}
                | random_time_outcome(
                    random_probe_order(candidates, seed, shared_anchor=anchor),
                    trials,
                    valid,
                    budget,
                    cap,
                    spec["random_launch_minimum_seconds"],
                )
                for seed in seeds
            ]
            time_caps[strategy][str(cap)] = {
                "outcomes": outcomes,
                "median_search_seconds": statistics.median(r["search_seconds"] for r in outcomes),
                "exact_reference_matches": sum(
                    r["candidate"] == block["oracle_candidate"] for r in outcomes
                ),
                "cutoffs": sum(r["cutoff_candidate"] is not None for r in outcomes),
            }

    def simulate(updates, ablation=None):
        records = horizon_trace(candidates, trials, workload, budget, updates, ablation)
        return outcome(records, valid, budget)

    primary_updates = protocol["horizon_updates"]
    result = {
        "block_id": block["block_id"],
        "reference_candidate": block["oracle_candidate"],
        "protocol_sha256": file_hash(root / "protocol.json"),
        "reference_trials_sha256": {
            path: digest
            for path, digest in block["trial_sha256"].items()
            if path.startswith("reference/") and "/grid/" in path
        },
        "random_k": random,
        "successive_halving": successive_halving(
            root, methods, protocol, candidates, trials, valid, budget
        ),
        "horizon": {str(updates): simulate(updates) for updates in spec["horizon_updates"]},
        "ablation_horizon": primary_updates,
        "ablations": {"full": simulate(primary_updates)}
        | {ablation: simulate(primary_updates, ablation) for ablation in spec["ablations"]},
    }
    if spec.get("random_time_caps_seconds"):
        result["random_time"] = {"design": spec["random_time_design"], "policies": time_caps}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-design", type=Path, help="Optional fixed process-time replay caps")
    args = parser.parse_args()
    manifest = yaml.safe_load(args.manifest.read_text())
    policy = manifest["policy_replay"]
    design_digest = {}
    if args.time_design:
        design = yaml.safe_load(args.time_design.read_text())
        caps, minimum = design["random_time_caps_seconds"], design["random_launch_minimum_seconds"]
        if (
            not math.isfinite(minimum)
            or minimum <= 0
            or not caps
            or any(not math.isfinite(cap) or cap < minimum for cap in caps)
        ):
            parser.error(
                "Time design requires finite caps no smaller than the positive launch allowance"
            )
        policy = policy | design
        design_digest["random_time_design_sha256"] = file_hash(args.time_design)
    results = {
        cell: replay(Path(case["evidence"]), policy) for cell, case in manifest["blocks"].items()
    }
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(
        args.output / "policy-replay.json",
        {
            "scope": "Retrospective replay of recorded full-fidelity reference probes. Summed trial process time excludes new certification. Policy seeds are not independent GPU runs.",
            "manifest_sha256": file_hash(args.manifest),
            "blocks": results,
        }
        | design_digest,
    )
    print(args.output / "policy-replay.json")


if __name__ == "__main__":
    main()
