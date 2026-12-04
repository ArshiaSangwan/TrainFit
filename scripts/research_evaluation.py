#!/usr/bin/env python3
"""Bounded serial comparison of shortlist, recovery, reference and horizon search."""

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from trainfit.config import Candidate, load_config
from trainfit.horizon import propose_probe
from trainfit.results import atomic_json, atomic_yaml, environment, file_hash, utc_now
from trainfit.runner import run_trial, source_identity
from trainfit.search import numerical_acceptance, rank, tune, verify
from trainfit.worker import require_burst

METHODS = [
    "top-k",
    "reference",
    "recovery-off",
    "recovery-on",
    "margin",
    "manual",
    "recovery-both",
    "default",
    "horizon",
    "random-k",
    "horizon-ablation",
]

HORIZON_VARIANTS = ("full", "no-stopping", "no-feasibility-weight", "no-cost-term")


def random_probe_order(candidates, seed: int, *, shared_anchor: bool = True):
    """Build a seeded permutation without reading any trial outcomes."""
    remaining = sorted(candidates, key=lambda c: (c.microbatch_size, c.checkpointing))
    if not remaining or len(set(remaining)) != len(remaining):
        raise ValueError("Random search requires unique legal candidates")
    prefix = [remaining.pop(0)] if shared_anchor else []
    random.Random(seed).shuffle(remaining)
    return prefix + remaining


def choose_horizon_variant(remaining, observed, workload, budget, updates, variant):
    ranked = rank(observed, budget)
    choice, decision = propose_probe(
        remaining,
        [] if variant == "no-feasibility-weight" else observed,
        ranked,
        workload,
        budget,
        updates,
    )
    if not ranked or not remaining:
        return choice, decision
    forecasts = decision["forecasts"]
    if variant == "no-stopping":
        best = max(forecasts, key=lambda row: row["projected_net_savings_seconds"])
        choice = Candidate(**best["candidate"])
        decision = dict(decision, reason="continue_until_all_probed", candidate=best["candidate"])
    elif variant == "no-cost-term":
        incumbent = ranked[0]["median_update_seconds"]

        def gain(row):
            return row["feasibility_weight"] * max(0, incumbent - row["predicted_update_seconds"])

        best = max(forecasts, key=gain)
        choice = Candidate(**best["candidate"]) if gain(best) > 0 else None
        decision = dict(
            decision,
            reason="positive_gross_savings" if choice else "no_positive_gross_savings",
            candidate=best["candidate"] if choice else None,
        )
    return choice, decision


def study_protocol(w, candidates, budget, methods, timed_steps, timeout):
    if (
        w.device != "cuda"
        or w.precision != "fp32"
        or budget <= 0
        or not math.isfinite(timeout)
        or timeout <= 0
        or timed_steps < w.timed_steps
        or not methods
        or len(set(methods)) != len(methods)
        or set(methods) - set(METHODS)
    ):
        raise ValueError(
            "Use FP32 CUDA, positive finite budget/timeout, distinct supported methods and long >= screen timing"
        )
    n = w.effective_sequences
    manual = [
        Candidate(1, False),
        Candidate(n // 2, False),
        Candidate(n, False),
        Candidate(n, True),
    ]
    return {
        "source_identity": source_identity(),
        "controller_hashes": {
            name: file_hash(Path(__file__).with_name(name))
            for name in (
                "research_evaluation.py",
                "reference_grid.py",
                "recovery_baseline.py",
                "check_target.py",
            )
        },
        "workload": asdict(w),
        "candidates": [asdict(c) for c in candidates],
        "budget_bytes": budget,
        "order": methods,
        "long_timed_steps": timed_steps,
        "timeout_seconds": timeout,
        "data_file_sha256": file_hash(w.data_path) if Path(w.data_path).is_file() else None,
        "promotion_rule": "margin: median-3*MAD <= best_median*1.03+3*best_MAD; fixed before measurement",
        "hypothesis": "Near-best valid finite-grid choice at worthwhile cost versus checkpoint-aware recovery; no required positive result",
        "manual_policy": [asdict(c) for c in manual if c in candidates],
        "operational_scope": "Measured warm-cache method invocation including numerical gate and fresh verification; staging and final archive excluded",
    }


def check_resume(root, spec):
    if json.loads((root / "protocol.json").read_text()) != spec:
        raise ValueError(
            "Resume source/controller/data/protocol mismatch; use a new study directory"
        )


def account_attempts(row):
    """Keep interrupted costs; an unobserved operational tail stays unavailable."""
    directory = Path(row["attempt_directory"])
    previous = json.loads((directory / "attempt.json").read_text())["previous_attempts"]
    row.setdefault(
        "latest_attempt_core_search_process_seconds", row.get("core_search_process_seconds", 0)
    )
    row.setdefault(
        "latest_attempt_operational_seconds", row.get("observed_warm_cache_operational_seconds")
    )
    prior, incomplete = 0, []
    for name in previous:
        path = Path(name)
        for p in path.rglob("config.json"):
            if "fresh-verify" in p.relative_to(path).parts:
                continue
            result = p.with_name("result.json")
            if result.exists():
                prior += json.loads(result.read_text()).get("parent_wall_seconds", 0)
            else:
                incomplete.append(str(p.parent))
    row.update(
        previous_attempts=previous,
        prior_attempt_process_seconds_lower_bound=prior,
        unaccounted_partial_trials=incomplete,
        core_search_cost_complete=not incomplete,
        core_search_process_seconds=row["latest_attempt_core_search_process_seconds"]
        + (prior if row["method"] != "default" else 0),
        operational_cost_complete=not previous
        and row["latest_attempt_operational_seconds"] is not None,
        observed_warm_cache_operational_seconds=row["latest_attempt_operational_seconds"]
        if not previous
        else None,
    )


def apply_matrix(args, parser):
    """Bind final blocks to declared conditions and deterministic method rotations."""
    if not args.matrix:
        if args.cell or args.pilot:
            parser.error("--cell/--pilot require --matrix")
        args.config = args.config or "configs/final/1b-512.yaml"
        args.memory_budget_gb = args.memory_budget_gb if args.memory_budget_gb is not None else 20
        args.methods = args.methods or METHODS[:5]
        return {}
    plan = yaml.safe_load(args.matrix.read_text())
    cell = next((c for c in plan["cells"] if c["id"] == args.cell), None)
    if cell is None:
        parser.error("Choose a declared --cell from the matrix")
    seed = args.seed if args.seed is not None else cell["seeds"][0]
    if seed not in cell["seeds"]:
        parser.error("Seed is not declared for this cell")
    offset = plan["method_rotation_offsets"][plan["block_seeds"].index(seed)]
    order = plan["methods"][offset:] + plan["methods"][:offset]
    if args.pilot:
        pilot = plan["first_pilot"]
        if (args.cell, seed) != (pilot["cell"], pilot["seed"]):
            parser.error("Pilot is restricted to its declared cell and seed")
        order = pilot["methods"]
    if (
        (args.config is not None and args.config != cell["config"])
        or (args.memory_budget_gb is not None and args.memory_budget_gb != cell["budget_gb"])
        or (args.methods is not None and args.methods != order)
        or args.timed_steps != plan["long_steps"]
        or args.timeout != plan["per_candidate_timeout_seconds"]
    ):
        parser.error("CLI overrides conflict with the declared final matrix")
    args.config, args.memory_budget_gb, args.seed, args.methods = (
        cell["config"],
        cell["budget_gb"],
        seed,
        order,
    )
    args.skip_extra_410m = True
    return {"matrix_sha256": file_hash(args.matrix), "matrix_cell": args.cell, "pilot": args.pilot}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--stop-epoch",
        type=float,
        help="UTC work deadline, earlier than allocation end by recovery reserve",
    )
    p.add_argument("--config")
    p.add_argument("--memory-budget-gb", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--horizon-updates", type=int, help="Remaining updates for the horizon method")
    p.add_argument("--horizon-variant", choices=HORIZON_VARIANTS)
    p.add_argument("--policy-seed", type=int, help="Permutation seed for random-k")
    p.add_argument(
        "--random-probes", type=int, help="Probe limit for random-k, including the anchor"
    )
    p.add_argument("--matrix", type=Path, help="Bind a final block to the predeclared YAML matrix")
    p.add_argument("--cell", help="Declared matrix condition, e.g. D1 or E3")
    p.add_argument("--pilot", action="store_true", help="Use the matrix's restricted first pilot")
    p.add_argument("--timed-steps", type=int, default=10)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--persistent", type=Path)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed methods; retry interrupted methods in new directories, retaining all attempts",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print validated protocol on CPU; launches no workers and writes no output",
    )
    p.add_argument(
        "--skip-extra-410m", action="store_true", help="Run only the declared workload block"
    )
    args = p.parse_args()
    matrix_binding = apply_matrix(args, p)
    if {"horizon", "horizon-ablation"} & set(args.methods):
        if args.horizon_updates is None or args.horizon_updates < 1:
            p.error("The horizon method requires a positive --horizon-updates")
    elif args.horizon_updates is not None:
        p.error("--horizon-updates requires the horizon method")
    if (args.horizon_variant is not None) != ("horizon-ablation" in args.methods):
        p.error("--horizon-variant is required for horizon-ablation only")
    if not math.isfinite(args.memory_budget_gb) or args.memory_budget_gb <= 0:
        p.error("Positive finite memory budget required")
    w, candidates = load_config(args.config)
    if args.seed is not None:
        w = replace(w, seed=args.seed)
    if "random-k" in args.methods:
        if args.policy_seed is None or args.policy_seed < 0:
            p.error("Random search requires a nonnegative --policy-seed")
        args.random_probes = 3 if args.random_probes is None else args.random_probes
        if not 1 <= args.random_probes <= len(candidates):
            p.error("--random-probes must be within the legal grid size")
    elif args.policy_seed is not None or args.random_probes is not None:
        p.error("Random search options require the random-k method")
    budget = int(args.memory_budget_gb * 1e9)
    spec = study_protocol(w, candidates, budget, args.methods, args.timed_steps, args.timeout)
    spec.update(matrix_binding)
    if args.horizon_updates is not None:
        spec["horizon_updates"] = args.horizon_updates
    if args.horizon_variant is not None:
        spec["horizon_variant"] = args.horizon_variant
    if "random-k" in args.methods:
        spec["random_policy"] = {
            "seed": args.policy_seed,
            "probe_limit": args.random_probes,
            "shared_anchor": True,
        }
    spec["extra_410m_enabled"] = not args.skip_extra_410m
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return
    if (
        args.stop_epoch is None
        or not math.isfinite(args.stop_epoch)
        or args.stop_epoch <= time.time()
    ):
        p.error("A future --stop-epoch is required for a GPU run")
    require_burst()
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8"
    )
    current_environment = environment()
    root = args.output.resolve()
    persistent = (args.persistent or Path.home() / "TrainFit_evidence" / root.name).resolve()
    if root.is_relative_to(persistent) or persistent.is_relative_to(root):
        p.error("Working and persistent result roots must be disjoint")
    if args.resume:
        check_resume(root, spec)
        check_resume(persistent, spec)
        original_environment = json.loads((root / "environment.json").read_text())
        for key in (
            "hostname",
            "gpu_name",
            "gpu_total_bytes",
            "gpu_capability",
            "software",
            "cuda_runtime",
            "cuda_environment",
        ):
            if original_environment.get(key) != current_environment.get(key):
                raise ValueError(
                    f"Resume hardware/software changed ({key}); use a new independent block"
                )
    else:
        root.mkdir(parents=True, exist_ok=False)
        persistent.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8"
    )
    if w.model_id.endswith("1b"):
        os.environ["HF_HUB_CACHE"] = str(Path(os.environ["SCRATCH"]) / "trainfit-1b-hub")
    else:
        os.environ["HF_HUB_CACHE"] = str(Path.home() / ".cache/huggingface/hub")
    ledger = json.loads((root / "operational-ledger.json").read_text()) if args.resume else []
    methods = json.loads((root / "methods.json").read_text()) if args.resume else []
    config = root / "effective-config.yaml"
    atomic_yaml(
        config,
        {
            "workload": asdict(w),
            "microbatches": sorted({c.microbatch_size for c in candidates}),
            "checkpoint_modes": sorted({c.checkpointing for c in candidates}),
        },
    )
    atomic_json(root / "protocol.json", spec)
    atomic_json(
        root
        / ("environment.json" if not args.resume else f"environment-resume-{time.time_ns()}.json"),
        current_environment,
    )
    shutil.copy2(root / "protocol.json", persistent / "protocol.json")

    def available(reserve):
        return time.time() + reserve < args.stop_epoch

    def mirror(directory):
        dest = persistent / directory.relative_to(root)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(directory, dest, dirs_exist_ok=True)
        os.environ["TRAINFIT_RESULTS_MIRROR"] = str(dest)

    def save(stage):
        for row in methods:
            if "attempt_directory" in row:
                account_attempts(row)
                atomic_json(Path(row["attempt_directory"]) / "completion.json", row)
        atomic_json(root / "operational-ledger.json", ledger)
        atomic_json(root / "methods.json", methods)
        shutil.copytree(root, persistent, dirs_exist_ok=True)
        archive = Path(os.environ["SCRATCH"]) / f"trainfit-{root.name}-{stage}.tar.gz"
        subprocess.run(
            [
                "tar",
                "--exclude=*.trace.json",
                "-czf",
                str(archive),
                "-C",
                str(root.parent),
                root.name,
            ],
            check=True,
        )
        shutil.copy2(archive, persistent / archive.name)
        atomic_json(
            persistent / (archive.name + ".sha256.json"),
            {"sha256": file_hash(archive), "archive": archive.name},
        )
        print("SNAPSHOT", stage, str(archive), flush=True)

    def phase(name, operation):
        start, utc = time.perf_counter(), utc_now()
        try:
            result = operation()
            ledger.append(
                {
                    "phase": name,
                    "start_utc": utc,
                    "seconds": time.perf_counter() - start,
                    "status": "completed",
                }
            )
            return result
        except Exception as exc:
            ledger.append(
                {
                    "phase": name,
                    "start_utc": utc,
                    "seconds": time.perf_counter() - start,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            raise
        finally:
            atomic_json(root / "operational-ledger.json", ledger)

    def command(script, *flags, log):
        with log.open("w") as stream:
            rc = subprocess.run(
                [sys.executable, script, *map(str, flags)],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=max(1, args.stop_epoch - time.time() + 5),
            ).returncode
        if rc:
            raise RuntimeError(f"{script} exited {rc}; see {log}")

    def check(rec, output):
        try:
            phase(
                str(output.relative_to(root)),
                lambda: command(
                    "scripts/check_target.py",
                    "--recommendation",
                    rec,
                    "--output",
                    output,
                    log=output.with_suffix(".log"),
                ),
            )
        finally:
            for path in (output, output.with_suffix(".log")):
                if path.exists():
                    destination = persistent / path.relative_to(root)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, destination)
        return output

    def accept(name, directory, rec, core_seconds, started, gate=None):
        try:
            gate = gate or check(rec, directory / "selected-check.json")
        except RuntimeError as exc:
            row = {
                "method": name,
                "attempt_directory": str(directory),
                "status": "rejected_numerical_gate",
                "error": str(exc),
                "core_search_process_seconds": core_seconds,
                "observed_warm_cache_operational_seconds": time.perf_counter() - started,
            }
            methods.append(row)
            save(name + "-rejected")
            return row
        mirror(directory)
        v = phase(
            name + "/fresh-verification",
            lambda: verify(
                rec,
                directory / "fresh-verify",
                args.timeout,
                correctness_evidence=gate,
                deadline_epoch=args.stop_epoch,
            ),
        )
        r = json.loads((directory / "fresh-verify/result.json").read_text())
        row = {
            "method": name,
            "attempt_directory": str(directory),
            "status": v["status"],
            "core_search_process_seconds": core_seconds,
            "candidate": r["candidate"],
            "fresh_result": str(directory / "fresh-verify/result.json"),
            "verification": str(directory / "fresh-verify/verification.json"),
            "numerical_evidence": str(gate),
            "observed_warm_cache_operational_seconds": time.perf_counter() - started,
            "operational_includes": "method search, selected numerical gate, fresh verification; final archive save excluded",
            "selected_result": str(rec),
        }
        methods.append(row)
        atomic_json(directory / "completion.json", row)
        print("METHOD_DONE", row, flush=True)
        save(name)
        return row

    def probe_variant(out):
        remaining = list(candidates)
        records, decisions = [], []
        workload = replace(w, timed_steps=args.timed_steps)
        while True:
            candidate, decision = choose_horizon_variant(
                remaining, records, workload, budget, args.horizon_updates, args.horizon_variant
            )
            decisions.append(decision)
            atomic_json(out / "probe-decisions.json", decisions)
            if candidate is None:
                return records
            remaining.remove(candidate)
            records.append(
                run_trial(
                    workload,
                    candidate,
                    out / f"probe-{candidate.name}",
                    budget,
                    args.timeout,
                    stop_on_budget_excess=True,
                    deadline_epoch=args.stop_epoch,
                )
            )

    try:
        for policy in args.methods:
            if any(m["method"] == policy for m in methods):
                continue
            reserve = (
                700
                if policy in {"top-k", "reference", "margin", "horizon", "horizon-ablation"}
                else 330
            )
            if not available(reserve):
                print("TIME_RESERVE", policy, flush=True)
                break
            out = root / policy
            previous_attempts = []
            retry = 0
            while out.exists():
                previous_attempts.append(out)
                retry += 1
                out = root / f"{policy}-retry-{retry:03d}"
            out.mkdir()
            atomic_json(
                out / "attempt.json",
                {
                    "method": policy,
                    "start_utc": utc_now(),
                    "previous_attempts": [str(a) for a in previous_attempts],
                    "operational_cost_complete": not previous_attempts,
                },
            )
            mirror(out)
            started = time.perf_counter()
            if policy in {"top-k", "margin", "horizon"}:
                summary = phase(
                    policy + "/search",
                    lambda out=out, policy=policy: tune(
                        w,
                        candidates,
                        budget,
                        out / "search",
                        args.timeout,
                        2,
                        args.timed_steps,
                        promotion_policy=policy,
                        deadline_epoch=args.stop_epoch,
                        horizon_updates=args.horizon_updates if policy == "horizon" else None,
                    ),
                )
                rec = out / "search/recommendation.yaml"
                if not rec.exists():
                    methods.append(
                        {
                            "method": policy,
                            "attempt_directory": str(out),
                            "status": summary["status"],
                            "core_search_process_seconds": summary["cumulative_trial_wall_seconds"],
                            "observed_warm_cache_operational_seconds": time.perf_counter()
                            - started,
                        }
                    )
                    save(policy)
                    continue
                accept(policy, out, rec, summary["cumulative_trial_wall_seconds"], started)
            elif policy in {"random-k", "horizon-ablation"}:
                if policy == "random-k":
                    order = random_probe_order(candidates, args.policy_seed)[: args.random_probes]
                    atomic_json(
                        out / "probe-order.json", [asdict(candidate) for candidate in order]
                    )
                    mirror(out)
                    records = phase(
                        policy + "/search",
                        lambda out=out, order=order: [
                            run_trial(
                                replace(w, timed_steps=args.timed_steps),
                                candidate,
                                out / f"probe-{candidate.name}",
                                budget,
                                args.timeout,
                                stop_on_budget_excess=True,
                                deadline_epoch=args.stop_epoch,
                            )
                            for candidate in order
                        ],
                    )
                else:
                    records = phase(policy + "/search", lambda out=out: probe_variant(out))
                core_seconds = sum(result["parent_wall_seconds"] for result in records)
                ranked = rank(records, budget)
                if not ranked:
                    methods.append(
                        {
                            "method": policy,
                            "attempt_directory": str(out),
                            "status": "no_feasible_candidate",
                            "core_search_process_seconds": core_seconds,
                            "observed_warm_cache_operational_seconds": time.perf_counter()
                            - started,
                        }
                    )
                    save(policy)
                    continue
                best = ranked[0]
                rec = out / "recommendation.yaml"
                atomic_yaml(
                    rec,
                    {
                        "workload": best["workload"],
                        "candidate": best["candidate"],
                        "selected_result": best,
                        "memory_budget_bytes": budget,
                        "status": "not_verified",
                    },
                )
                accept(policy, out, rec, core_seconds, started)
            elif policy in {"reference", "manual"}:
                phase(
                    policy + "/full-grid",
                    lambda out=out, policy=policy: command(
                        "scripts/reference_grid.py",
                        "--config",
                        config,
                        "--output",
                        out / "grid",
                        "--memory-budget-gb",
                        args.memory_budget_gb,
                        "--early-budget-rejection",
                        "--timed-steps",
                        args.timed_steps,
                        "--timeout",
                        args.timeout,
                        "--stop-epoch",
                        args.stop_epoch,
                        *(["--manual-only"] if policy == "manual" else []),
                        log=out / "command.log",
                    ),
                )
                summary = json.loads((out / "grid/summary.json").read_text())
                records = [json.loads(p.read_text()) for p in (out / "grid").glob("*/result.json")]
                feasible = rank(records, budget)
                valid = []
                gates = {}
                audits = []
                for result in feasible:
                    c = Candidate(**result["candidate"])
                    rec = out / f"{c.name}.yaml"
                    gate = out / f"{c.name}-check.json"
                    atomic_yaml(
                        rec,
                        {
                            "workload": result["workload"],
                            "candidate": result["candidate"],
                            "selected_result": result,
                            "memory_budget_bytes": budget,
                            "status": "not_verified",
                        },
                    )
                    try:
                        check(rec, gate)
                    except RuntimeError:
                        pass
                    binding = (
                        numerical_acceptance(
                            json.loads(gate.read_text()),
                            replace(w, timed_steps=args.timed_steps),
                            c,
                            result,
                        )
                        if gate.exists()
                        else {"status": "missing_check"}
                    )
                    audits.append(
                        {
                            "candidate": asdict(c),
                            "binding": binding,
                            "gate": str(gate),
                            "sha256": file_hash(gate) if gate.exists() else None,
                        }
                    )
                    if (
                        binding["status"] == "passed"
                        and binding.get("execution_settings_binding") == "matched"
                    ):
                        valid.append(result)
                        gates[c.name] = gate
                atomic_json(
                    out / "numerically-valid-reference.json",
                    {
                        "valid_candidates": [r["candidate"] for r in valid],
                        "checked_count": len(feasible),
                        "audits": audits,
                        "complete_reference_grid": policy == "reference"
                        and summary["complete_reference_grid"]
                        and all(
                            a["binding"]["status"] != "missing_check"
                            and not a["binding"].get("identity_mismatches")
                            for a in audits
                        ),
                    },
                )
                if not valid:
                    methods.append(
                        {
                            "method": policy,
                            "attempt_directory": str(out),
                            "status": "no_numerically_valid_candidate",
                            "core_search_process_seconds": summary["exhaustive_wall_seconds"],
                            "observed_warm_cache_operational_seconds": time.perf_counter()
                            - started,
                        }
                    )
                    save(policy)
                    continue
                best = valid[0]
                name = Candidate(**best["candidate"]).name
                rec = out / "recommendation.yaml"
                atomic_yaml(
                    rec,
                    {
                        "workload": best["workload"],
                        "candidate": best["candidate"],
                        "selected_result": best,
                        "memory_budget_bytes": budget,
                        "status": "not_verified",
                    },
                )
                accept(policy, out, rec, summary["exhaustive_wall_seconds"], started, gates[name])
            elif policy == "default":
                result = phase(
                    "default/measurement",
                    lambda out=out: run_trial(
                        replace(w, timed_steps=args.timed_steps),
                        Candidate(1, False),
                        out / "measurement",
                        budget,
                        args.timeout,
                        stop_on_budget_excess=True,
                        deadline_epoch=args.stop_epoch,
                    ),
                )
                eligible = rank([result], budget)
                if not eligible:
                    methods.append(
                        {
                            "method": policy,
                            "attempt_directory": str(out),
                            "status": "default_infeasible_or_failed",
                            "core_search_process_seconds": 0,
                            "default_measurement_process_seconds": result["parent_wall_seconds"],
                        }
                    )
                    save(policy)
                    continue
                rec = out / "recommendation.yaml"
                atomic_yaml(
                    rec,
                    {
                        "workload": result["workload"],
                        "candidate": result["candidate"],
                        "selected_result": result,
                        "memory_budget_bytes": budget,
                        "status": "not_verified",
                    },
                )
                row = accept(policy, out, rec, 0, started)
                row["default_measurement_process_seconds"] = result["parent_wall_seconds"]
                save(policy)
            else:
                flags = (
                    ["--checkpointing"]
                    if policy == "recovery-on"
                    else ["--both-checkpoint-modes"]
                    if policy == "recovery-both"
                    else []
                )
                phase(
                    policy + "/search",
                    lambda out=out, flags=flags: command(
                        "scripts/recovery_baseline.py",
                        "--config",
                        config,
                        "--output",
                        out / "search",
                        "--memory-budget-gb",
                        args.memory_budget_gb,
                        "--timed-steps",
                        args.timed_steps,
                        "--timeout",
                        args.timeout,
                        "--stop-epoch",
                        args.stop_epoch,
                        *flags,
                        log=out / "command.log",
                    ),
                )
                summary = json.loads((out / "search/summary.json").read_text())
                result = summary["selected_result"]
                if result is None:
                    methods.append(
                        {
                            "method": policy,
                            "attempt_directory": str(out),
                            "status": "no_feasible_candidate",
                            "core_search_process_seconds": summary["wall_seconds"],
                            "observed_warm_cache_operational_seconds": time.perf_counter()
                            - started,
                        }
                    )
                    save(policy)
                    continue
                rec = out / "recommendation.yaml"
                atomic_yaml(
                    rec,
                    {
                        "workload": result["workload"],
                        "candidate": result["candidate"],
                        "selected_result": result,
                        "memory_budget_bytes": budget,
                        "status": "not_verified",
                    },
                )
                accept(policy, out, rec, summary["wall_seconds"], started)
        # Practical separate workload: eager 410M S512/9 GB, never pool with 1B.
        if not args.skip_extra_410m and not args.resume and available(520):
            os.environ["HF_HUB_CACHE"] = str(Path.home() / ".cache/huggingface/hub")
            cfg = "configs/final/410m-512.yaml"
            small, grid = load_config(cfg)
            out = root / "410m-512-eager"
            out.mkdir()
            mirror(out)
            started = time.perf_counter()
            s = phase(
                "410m-512-eager/search",
                lambda: tune(
                    small,
                    grid,
                    9_000_000_000,
                    out / "search",
                    args.timeout,
                    2,
                    args.timed_steps,
                    deadline_epoch=args.stop_epoch,
                ),
            )
            rec = out / "search/recommendation.yaml"
            if rec.exists():
                gate = check(rec, out / "selected-check.json")
                mirror(out)
                v = phase(
                    "410m-512-eager/verify",
                    lambda: verify(
                        rec,
                        out / "fresh-verify",
                        args.timeout,
                        correctness_evidence=gate,
                        deadline_epoch=args.stop_epoch,
                    ),
                )
                atomic_json(
                    out / "completion.json",
                    {
                        "status": v["status"],
                        "operational_seconds": time.perf_counter() - started,
                        "search": s,
                    },
                )
                save("410m-512-eager")
        atomic_json(
            root / "completion.json",
            {
                "status": "completed"
                if len(methods) == len(args.methods)
                else "partial_time_limit",
                "methods_completed": len(methods),
                "utc": utc_now(),
            },
        )
    finally:
        save("final")


if __name__ == "__main__":
    main()
