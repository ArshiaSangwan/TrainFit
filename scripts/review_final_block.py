#!/usr/bin/env python3
"""Audit one final experiment block and derive comparisons from its immutable records."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from trainfit.config import Candidate, Workload, digest
from trainfit.horizon import propose_probe
from trainfit.results import atomic_json, file_hash
from trainfit.runner import source_identity, valid_budget_rejection, valid_success
from trainfit.search import comparison_key, feasible, numerical_acceptance, plot_results, rank

HORIZONS = (100, 500, 1000, 5000)
COST_SCOPES = (
    ("search_process", "search_process_seconds_observed"),
    ("operational", "operational_seconds"),
    ("selected_certification", "selected_certification_seconds"),
)


def read(path):
    return json.loads(path.read_text())


def crossover(cost, time, base_cost, base_time):
    if None in (cost, time, base_cost, base_time):
        return {"status": "unavailable", "updates": None, "horizon_seconds": None}
    delta_cost = cost - base_cost
    savings = base_time - time
    horizons = {
        str(u): {"method": cost + u * time, "baseline": base_cost + u * base_time} for u in HORIZONS
    }
    if savings == 0 and delta_cost == 0:
        status, updates = "identical_projected_cost", None
    elif savings > 0:
        status, updates = "crossover", max(0, math.ceil(delta_cost / savings))
    elif delta_cost < 0:
        status, updates = (
            ("temporary_cost_advantage" if savings < 0 else "cheaper_equal_latency"),
            None,
        )
    else:
        status, updates = "no_eventual_savings", None
    return {"status": status, "updates": updates, "horizon_seconds": horizons}


def horizon_decisions(comparison):
    """Find all cheapest verified methods at every integer update horizon."""
    scopes = {}
    for scope, field in COST_SCOPES:
        lines, excluded = {}, {}
        for row in comparison["methods"]:
            method, cost, latency = row["method"], row[field], row["reference_update_seconds"]
            if row["status"] != "verified":
                excluded[method] = row["status"]
            elif not comparison["oracle_complete"] or latency is None:
                excluded[method] = "unavailable_reference_latency"
            elif cost is None or (scope == "search_process" and not row["search_cost_complete"]):
                excluded[method] = "incomplete_cost"
            else:
                lines[method] = Fraction(str(cost)), Fraction(str(latency))
        # Their order is constant between intersections. Include the integer
        # on each side of an intersection and any exact integer tie.
        starts = {0} if lines else set()
        for (cost, latency), (other_cost, other_latency) in combinations(lines.values(), 2):
            if latency == other_latency:
                continue
            crossing = (other_cost - cost) / (latency - other_latency)
            if crossing >= 0:
                starts.update((math.floor(crossing), math.floor(crossing) + 1))
        intervals = []
        ordered = sorted(starts)
        for i, start in enumerate(ordered):
            end = ordered[i + 1] - 1 if i + 1 < len(ordered) else None
            totals = {m: cost + start * latency for m, (cost, latency) in lines.items()}
            best = min(totals.values())
            winners = sorted(m for m, total in totals.items() if total == best)
            if intervals and intervals[-1]["methods"] == winners:
                intervals[-1]["last_update_count"] = end
            else:
                intervals.append(
                    {"first_update_count": start, "last_update_count": end, "methods": winners}
                )
        scopes[scope] = {
            "eligible_methods": sorted(lines),
            "excluded_methods": excluded,
            "intervals": intervals,
        }
    return scopes


def audit_horizon_probes(search: Path, trials: dict, budget: int) -> dict:
    """Recompute proposal order and stopping from the measured prefix of each decision."""
    spec = read(search / "search-config.json")
    summary = read(search / "summary.json")
    if spec["source_identity"] != source_identity():
        raise ValueError("Use the measured package source to replay adaptive probe decisions")
    work = Workload(**(spec["workload"] | {"timed_steps": spec["promotion_steps"]}))
    remaining = [Candidate(**c) for c in spec["candidates"]]
    horizon = spec["horizon_updates"]
    observed, trace = [], []
    decisions = read(search / "probe-decisions.json")
    for i, recorded in enumerate(decisions):
        if recorded["reason"] == "time_limit":
            expected, candidate = {"reason": "time_limit"}, None
        else:
            candidate, expected = propose_probe(
                remaining, observed, rank(observed, budget), work, budget, horizon
            )
        if expected != recorded or (candidate is None) != (i == len(decisions) - 1):
            raise ValueError(f"Adaptive decision {i + 1} disagrees with its measured prefix")
        if candidate is None:
            break
        remaining.remove(candidate)
        result = trials[search / f"probe-{candidate.name}" / "result.json"]
        if result["candidate"] != asdict(candidate):
            raise ValueError("Probe result is for the wrong candidate")
        observed.append(result)
        forecast = next(
            (f for f in recorded.get("forecasts", []) if f["candidate"] == result["candidate"]),
            None,
        )
        trace.append(
            {
                "trial_id": result["trial_id"],
                "candidate": candidate.name,
                "status": result["status"],
                "wall_seconds": result["parent_wall_seconds"],
                "median_update_seconds": result.get("median_update_seconds"),
                "guard_reserved_bytes": result.get("guard_peak_reserved_bytes"),
                "forecast": forecast,
            }
        )
    winner = rank(observed, budget)
    if (
        not decisions
        or summary["probe_trial_ids"] != [r["trial_id"] for r in observed]
        or summary["unmeasured_candidates"] != [asdict(c) for c in remaining]
        or summary["stop_reason"] != decisions[-1]["reason"]
        or summary.get("selected_trial") != (winner[0]["trial_id"] if winner else None)
    ):
        raise ValueError("Adaptive summary disagrees with replayed evidence")
    return {
        "horizon_updates": horizon,
        "probes": trace,
        "stop_reason": summary["stop_reason"],
        "unmeasured_count": len(remaining),
        "best_remaining_projected_savings_seconds": max(
            (f["projected_net_savings_seconds"] for f in decisions[-1].get("forecasts", [])),
            default=None,
        ),
    }


def replay_memory_forecast(grid, workload, budget, horizon, candidates):
    """Ablate memory weighting using complete, measured reference trial records."""
    indexed = {Candidate(**r["candidate"]): r for r in grid}
    replay = {}
    for label, use_memory in (("memory_weighted", True), ("latency_only", False)):
        remaining, observed = list(candidates), []
        while remaining:
            candidate, _ = propose_probe(
                remaining,
                observed if use_memory else [],
                rank(observed, budget),
                workload,
                budget,
                horizon,
            )
            if candidate is None:
                break
            remaining.remove(candidate)
            observed.append(indexed[candidate])
        ranked = rank(observed, budget)
        replay[label] = {
            "trials": [{"trial_id": r["trial_id"], "status": r["status"]} for r in observed],
            "selected": Candidate(**ranked[0]["candidate"]).name if ranked else None,
            "component_trial_seconds": sum(r["parent_wall_seconds"] for r in observed),
        }
    return {
        "scope": "Retrospective ablation on measured reference trials. Component cost reuses their recorded process times. Independent search wall time is unavailable for these replays.",
        "horizon_updates": horizon,
        "methods": replay,
    }


def review(root):
    root = root.resolve()
    protocol = read(root / "protocol.json")
    budget = protocol["budget_bytes"]
    source = protocol["source_identity"]

    def local(path):
        marker = f"/{root.name}/"
        original = str(path)
        if marker not in original:
            raise ValueError(f"Evidence path is outside the block: {original}")
        result = (root / original.split(marker, 1)[1]).resolve()
        if not result.is_relative_to(root):
            raise ValueError(f"Evidence path escapes the block: {original}")
        return result

    trials = {}
    hashes = {}
    workload_fields = set(protocol["workload"]) - {"timed_steps"}
    load_source = None
    hardware = None
    for path in sorted(root.rglob("result.json")):
        result, request = read(path), read(path.with_name("config.json"))
        if (
            request["source_identity"] != source
            or request["data_file_sha256"] != protocol["data_file_sha256"]
        ):
            raise ValueError(f"Mixed source or packed data: {path}")
        if any(request["workload"][k] != protocol["workload"][k] for k in workload_fields):
            raise ValueError(f"Trial workload differs from the declared block: {path}")
        if request["memory_budget_bytes"] != budget or request["workload"]["timed_steps"] not in {
            protocol["long_timed_steps"],
            protocol["workload"]["timed_steps"],
        }:
            raise ValueError(f"Trial timing window or budget differs from the block: {path}")
        if result["status"] in {"ok", "budget_exceeded"} and (
            result["worker_returncode"] != 0
            or not (valid_success(result, request) or valid_budget_rejection(result, request))
        ):
            raise ValueError(f"Incomplete claimed timing or budget probe: {path}")
        if result["status"] in {"ok", "budget_exceeded"}:
            env = result["environment"]
            identity = {
                key: env.get(key)
                for key in (
                    "gpu_name",
                    "gpu_total_bytes",
                    "gpu_capability",
                    "software",
                    "cuda_runtime",
                    "execution_settings",
                )
            }
            if hardware is None:
                hardware = identity
            if hardware != identity:
                raise ValueError(
                    f"Successful trials have different hardware or execution controls: {path}"
                )
            if load_source is None:
                load_source = env["source_sha256"]
            if (
                env["source_sha256"] != load_source
                or not env.get("execution_settings")
                or result["data_manifest"]["sha256"] != protocol["data_file_sha256"]
            ):
                raise ValueError(f"Successful or over-budget trial has unmatched evidence: {path}")
        trials[path] = result
        hashes[str(path.relative_to(root))] = file_hash(path)
    if not trials:
        raise ValueError("No completed attempt records")
    methods = read(root / "methods.json")
    by_method = {m["method"]: m for m in methods}
    if len(by_method) != len(methods) or set(by_method) - set(protocol["order"]):
        raise ValueError("Duplicate or unexpected method evidence")
    ledger = {
        p["phase"]: p["seconds"]
        for p in read(root / "operational-ledger.json")
        if p["status"] == "completed"
    }

    def binding(path, timing):
        gate = read(path)
        return numerical_acceptance(
            gate, Workload(**timing["workload"]), Candidate(**timing["candidate"]), timing
        )

    reference, oracle_complete = [], False
    ref_method = by_method.get("reference")
    if ref_method and ref_method.get("attempt_directory"):
        directory = local(ref_method["attempt_directory"])
        grid = [r for p, r in trials.items() if p.is_relative_to(directory / "grid")]
        audit_path = directory / "numerically-valid-reference.json"
        if audit_path.is_file():
            audited = read(audit_path)
            feasible_records = rank(grid, budget)
            audited_names = set()
            checked = {Candidate(**a["candidate"]).name: a for a in audited.get("audits", [])}
            for timing in feasible_records:
                candidate = Candidate(**timing["candidate"])
                entry = checked.get(candidate.name)
                if not entry or not entry["sha256"]:
                    continue
                gate = local(entry["gate"])
                if file_hash(gate) != entry["sha256"]:
                    raise ValueError(f"Reference gate hash differs: {gate}")
                gate_binding = binding(gate, timing)
                if gate_binding != entry["binding"]:
                    raise ValueError(f"Reference gate binding differs: {gate}")
                if (
                    not gate_binding["identity_mismatches"]
                    and gate_binding["execution_settings_binding"] == "matched"
                ):
                    audited_names.add(candidate.name)
                    if gate_binding["status"] == "passed":
                        reference.append(timing)
            expected = {Candidate(**c).name for c in protocol["candidates"]}
            observed = {
                Candidate(**r["candidate"]).name
                for r in grid
                if r["status"] in {"ok", "budget_exceeded", "oom"}
            }
            oracle_complete = (
                audited["complete_reference_grid"]
                and observed == expected
                and len(grid) == len(expected)
                and len(audited_names) == len(feasible_records)
            )
    common = {Candidate(**r["candidate"]).name: r for r in reference} if oracle_complete else {}
    oracle = reference[0] if reference and oracle_complete else None

    rows, fresh, adaptive_trace = [], {}, None
    components = []
    for name in protocol["order"]:
        method = by_method.get(name, {})
        if name == "horizon" and method.get("attempt_directory"):
            search = local(method["attempt_directory"]) / "search"
            if (search / "summary.json").is_file():
                adaptive_trace = audit_horizon_probes(search, trials, budget)
        prefix = f"{name}-retry-"
        attempt_dirs = [
            path
            for path in root.iterdir()
            if path.is_dir() and (path.name == name or path.name.startswith(prefix))
        ]
        row = {
            "method": name,
            "status": method.get("status", "interrupted" if attempt_dirs else "not_run"),
            "candidate": None,
            "search_process_seconds_observed": method.get("core_search_process_seconds"),
            "search_cost_complete": method.get("core_search_cost_complete"),
            "operational_seconds": method.get("observed_warm_cache_operational_seconds"),
            "selected_certification_seconds": None,
            "reference_update_seconds": None,
            "reference_regret_percent": None,
            "exact_oracle_match": None,
            "near_tie": None,
            "fresh_update_seconds": None,
            "useful_targets_per_second": None,
            "fresh_speedup_over_default": None,
            "guard_reserved_gib": None,
            "peak_allocated_gib": None,
        }
        attempts = [
            r
            for p, r in trials.items()
            if p.relative_to(root).parts[0] == name
            or p.relative_to(root).parts[0].startswith(prefix)
        ]
        row["attempt_status_counts"] = dict(Counter(r["status"] for r in attempts))
        search_attempts = [
            r
            for r in attempts
            if r.get("evidence_path") is None or "/fresh-verify/" not in r["evidence_path"]
        ]
        if name != "default" and search_attempts:
            measured_cost = sum(r["parent_wall_seconds"] for r in search_attempts)
            reported_cost = row["search_process_seconds_observed"]
            if reported_cost is not None and not math.isclose(
                reported_cost, measured_cost, rel_tol=1e-9
            ):
                raise ValueError(f"Method search cost disagrees with attempts: {name}")
            setup = sum(r.get("setup_seconds", 0) for r in search_attempts)
            warmup = sum(r.get("warmup_seconds", 0) for r in search_attempts)
            timed = sum(sum(r.get("measured_update_seconds", [])) for r in search_attempts)
            startup = sum(
                max(0, r["parent_wall_seconds"] - r["runtime_wall_seconds"])
                for r in search_attempts
                if "runtime_wall_seconds" in r
            )
            components.append(
                {
                    "method": name,
                    "setup": setup,
                    "warmup": warmup,
                    "timed": timed,
                    "startup": startup,
                    "unpartitioned": max(0, measured_cost - setup - warmup - timed - startup),
                }
            )
        row["unaccounted_partial_trial_count"] = (
            len(method.get("unaccounted_partial_trials", []))
            if method
            else sum(
                not path.with_name("result.json").is_file()
                for directory in attempt_dirs
                for path in directory.rglob("config.json")
            )
        )
        if row["status"] == "verified":
            path = local(method["fresh_result"])
            timing = trials[path]
            verify = read(local(method["verification"]))
            gate = local(method["numerical_evidence"])
            b = binding(gate, timing)
            if (
                verify["status"] != "verified"
                or not verify["performance_memory_verified"]
                or not feasible(timing, budget)
                or timing["candidate"] != method["candidate"]
                or file_hash(gate) != verify["correctness"]["sha256"]
                or b["status"] != "passed"
                or b["execution_settings_binding"] != "matched"
            ):
                raise ValueError(f"Verification is unbound or failed: {name}")
            fresh[name] = timing
            c = Candidate(**timing["candidate"])
            phases = [
                "default/measurement"
                if name == "default"
                else f"{name}/full-grid"
                if name in {"manual", "reference"}
                else f"{name}/search",
                str(gate.relative_to(root)),
                f"{name}/fresh-verification",
            ]
            certified = (
                sum(ledger[p] for p in phases)
                if method.get("operational_cost_complete") and all(p in ledger for p in phases)
                else None
            )
            ref = common.get(c.name)
            if ref and comparison_key(ref) != comparison_key(timing):
                raise ValueError(f"Fresh and reference measurements are unmatched: {name}")
            regret = (
                100 * (ref["median_update_seconds"] / oracle["median_update_seconds"] - 1)
                if ref
                else None
            )
            row.update(
                candidate=c.name,
                selected_certification_seconds=certified,
                fresh_update_seconds=timing["median_update_seconds"],
                useful_targets_per_second=timing["useful_tokens_per_second"],
                guard_reserved_gib=timing["guard_peak_reserved_bytes"] / 2**30,
                peak_allocated_gib=timing["peak_allocated_bytes"] / 2**30,
                reference_update_seconds=ref["median_update_seconds"] if ref else None,
                reference_regret_percent=regret,
                near_tie=regret <= 1 if regret is not None else None,
                exact_oracle_match=timing["candidate"] == oracle["candidate"] if ref else None,
            )
        rows.append(row)
    if (
        len({comparison_key(r) for r in fresh.values()}) > 1
        or len({r["environment"]["hostname"] for r in fresh.values()}) > 1
    ):
        raise ValueError("Fresh methods do not share the same measured workload and node")
    if len({(r["environment"]["slurm"]["SLURM_JOB_ID"], r["pid"]) for r in fresh.values()}) != len(
        fresh
    ):
        raise ValueError("Fresh method workers must be independent")
    if "default" in fresh:
        for row in rows:
            if row["fresh_update_seconds"] is not None:
                row["fresh_speedup_over_default"] = (
                    fresh["default"]["median_update_seconds"] / row["fresh_update_seconds"]
                )
    pairwise = []
    for row in rows:
        for base in rows:
            if row is base or base["method"] not in {"default", "recovery-on", "recovery-both"}:
                continue
            for scope, cost_key in COST_SCOPES:

                def cost(r, scope=scope, cost_key=cost_key):
                    return (
                        None
                        if scope == "search_process" and not r["search_cost_complete"]
                        else r[cost_key]
                    )

                pairwise.append(
                    dict(
                        method=row["method"],
                        baseline=base["method"],
                        scope=scope,
                        **crossover(
                            cost(row),
                            row["reference_update_seconds"],
                            cost(base),
                            base["reference_update_seconds"],
                        ),
                    )
                )
    result = {
        "protocol": protocol,
        "hardware": hardware,
        "block_id": root.name,
        "measured_nodes": sorted(
            {
                r["environment"]["hostname"]
                for r in trials.values()
                if r.get("environment", {}).get("hostname")
            }
        ),
        "oracle_complete": oracle_complete,
        "oracle_candidate": Candidate(**oracle["candidate"]).name if oracle else None,
        "methods": rows,
        "pairwise": pairwise,
        "search_cost_components": components,
        "trial_sha256": hashes,
        "reference_trial_counts": dict(
            Counter(
                r["status"]
                for p, r in trials.items()
                if p.relative_to(root).parts[0].startswith("reference")
                and p.parent.name.startswith("reference-")
            )
        ),
        "scope": "One declared block. Actual independent methods, observed warm-cache costs and component accounting. Horizons are projections. No block-level uncertainty from one run.",
    }
    if adaptive_trace is not None:
        result["horizon_probe_trace"] = adaptive_trace
        if oracle_complete:
            result["memory_forecast_ablation"] = replay_memory_forecast(
                grid,
                Workload(**(protocol["workload"] | {"timed_steps": protocol["long_timed_steps"]})),
                budget,
                adaptive_trace["horizon_updates"],
                [Candidate(**c) for c in protocol["candidates"]],
            )
    return result, reference


def plot_comparison(result, output):
    import matplotlib

    from plot_style import METHOD_LABELS

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        r
        for r in result["methods"]
        if r["reference_regret_percent"] is not None and r["search_cost_complete"]
    ]
    if not rows:
        return
    colors = {
        "default": "#6c7785",
        "manual": "#a46512",
        "reference": "#5e62a5",
        "recovery-both": "#187e73",
    }
    figsize = (8, max(3.5, 1.6 + 0.5 * len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    for ax, key, label in [
        (axes[0], "search_process_seconds_observed", "Search process time (s)"),
        (axes[1], "reference_regret_percent", "Latency regret (%)"),
    ]:
        values = [r[key] for r in rows]
        bars = ax.barh(
            [METHOD_LABELS.get(r["method"], r["method"]) for r in rows],
            values,
            color=[colors.get(r["method"], "#2d709c") for r in rows],
        )
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set(xlabel=label, xlim=(0, max(max(values) * 1.23, 1)))
        ax.invert_yaxis()
    fig.suptitle("Measured search cost and configuration quality")
    fig.savefig(output / "cost-quality.png", dpi=180)
    plt.close(fig)

    components = [
        r for r in result["search_cost_components"] if r["method"] in {a["method"] for a in rows}
    ]
    if components:
        fig, ax = plt.subplots(figsize=(7.8, 3.6), constrained_layout=True)
        names = [METHOD_LABELS.get(r["method"], r["method"]) for r in components]
        left = [0.0] * len(names)
        for key, label, color in (
            ("startup", "Process start / exit", "#2d709c"),
            ("setup", "Worker setup", "#d88f3e"),
            ("warmup", "Warmup", "#187e73"),
            ("timed", "Timed updates", "#76568b"),
            ("unpartitioned", "Unpartitioned", "#8a8d92"),
        ):
            durations = [r[key] for r in components]
            ax.barh(names, durations, left=left, label=label, color=color)
            left = [a + b for a, b in zip(left, durations, strict=True)]
        ax.set(xlabel="Search trial-process seconds", title="Measured search time by worker phase")
        ax.invert_yaxis()
        ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
        fig.savefig(output / "cost-components.png", dpi=180)
        plt.close(fig)

    baseline = next(
        (row for name in ("recovery-both", "recovery-on") for row in rows if row["method"] == name),
        None,
    )
    if baseline:
        baseline_label = METHOD_LABELS[baseline["method"]]
        fig, ax = plt.subplots(figsize=(7.8, 4), constrained_layout=True)
        updates = (0, *HORIZONS)
        for row in rows:
            delta = [
                row["search_process_seconds_observed"]
                - baseline["search_process_seconds_observed"]
                + u * (row["reference_update_seconds"] - baseline["reference_update_seconds"])
                for u in updates
            ]
            ax.plot(
                updates,
                delta,
                marker="o",
                label=METHOD_LABELS.get(row["method"], row["method"]),
                color=colors.get(row["method"]),
            )
        ax.axhline(0, color="#909090", linestyle=":", zorder=0)
        ax.set(
            xlabel="Future optimizer updates",
            ylabel=f"Projected seconds vs. {baseline_label}",
            title="Amortization using measured search cost and reference latency",
        )
        ax.legend(frameon=False, loc="best")
        fig.savefig(output / "horizon.png", dpi=180)
        plt.close(fig)


def plot_probe_trace(result, output):
    from plot_style import METHOD_COLORS, use_course_style

    use_course_style()
    import matplotlib.pyplot as plt

    trace = result["horizon_probe_trace"]
    probes = trace["probes"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), sharex=True, constrained_layout=True)
    for ax, measured, forecast, scale, label in (
        (axes[0], "guard_reserved_bytes", "predicted_reserved_bytes", 1e9, "Reserved memory (GB)"),
        (axes[1], "median_update_seconds", "predicted_update_seconds", 1, "Update latency (s)"),
    ):
        for key, values, marker, color in (
            ("Measured", [r[measured] for r in probes], "D", METHOD_COLORS["horizon"]),
            (
                "Forecast before probe",
                [(r["forecast"] or {}).get(forecast) for r in probes],
                "x",
                METHOD_COLORS["reference"],
            ),
        ):
            points = [(i, value / scale) for i, value in enumerate(values) if value is not None]
            if points:
                x, y = zip(*points, strict=True)
                ax.scatter(x, y, label=key, marker=marker, color=color, s=45, zorder=3)
        ax.set_ylabel(label)
        ax.set_xticks(
            range(len(probes)),
            [r["candidate"] for r in probes],
            rotation=30 if len(probes) > 3 else 0,
        )
        ax.grid(axis="y")
    axes[0].axhline(
        result["protocol"]["budget_bytes"] / 1e9,
        color=METHOD_COLORS["default"],
        linestyle="--",
        label="Allocator budget",
    )
    axes[0].legend(frameon=False, fontsize="small")
    fig.suptitle(f"Adaptive probe sequence for {trace['horizon_updates']:,} planned updates")
    fig.savefig(output / "probe-trace.png")
    fig.savefig(output / "probe-trace.pdf")
    plt.close(fig)


def horizon_contrast(reference_run: Path, peer_run: Path) -> dict:
    """Compare two observed horizon inputs using one audited same-workload reference."""
    primary, reference = review(reference_run)
    peer, _ = review(peer_run)
    keys = (
        "source_identity",
        "controller_hashes",
        "workload",
        "candidates",
        "budget_bytes",
        "long_timed_steps",
        "data_file_sha256",
    )
    if (
        not primary["oracle_complete"]
        or any(primary["protocol"][k] != peer["protocol"][k] for k in keys)
        or primary["hardware"] != peer["hardware"]
        or primary["measured_nodes"] != peer["measured_nodes"]
    ):
        raise ValueError("The contrast needs an audited reference and equivalent workload and node")
    timing = {Candidate(**r["candidate"]).name: r["median_update_seconds"] for r in reference}
    rows = []
    for block in (primary, peer):
        method = next(r for r in block["methods"] if r["method"] == "horizon")
        trace = block["horizon_probe_trace"]
        if (
            method["status"] != "verified"
            or method["candidate"] not in timing
            or not method["search_cost_complete"]
        ):
            raise ValueError("Each horizon outcome must be verified and present in the reference")
        rows.append(
            {
                "block": block["block_id"],
                "input_updates": trace["horizon_updates"],
                "probe_count": len(trace["probes"]),
                "candidate": method["candidate"],
                "reference_update_seconds": timing[method["candidate"]],
                "fresh_update_seconds": method["fresh_update_seconds"],
                "cost_seconds": {scope: method[field] for scope, field in COST_SCOPES},
            }
        )
    rows.sort(key=lambda row: row["input_updates"])
    if rows[0]["input_updates"] == rows[1]["input_updates"]:
        raise ValueError("The runs must use distinct horizon inputs")
    projections = {}
    for row in rows:
        updates = row["input_updates"]
        projections[str(updates)] = {
            scope: {
                str(r["input_updates"]): (
                    r["cost_seconds"][scope] + updates * r["reference_update_seconds"]
                )
                for r in rows
                if r["cost_seconds"][scope] is not None
            }
            for scope, _ in COST_SCOPES
        }
    return {
        "scope": "Independently executed search inputs on one matched workload. Training totals project common reference update latency.",
        "runs": rows,
        "projected_total_seconds": projections,
    }


def plot_horizon_contrast(comparison: dict, output: Path) -> None:
    from plot_style import METHOD_COLORS, use_course_style

    use_course_style()
    import matplotlib.pyplot as plt

    short, long = comparison["runs"]
    c0 = long["cost_seconds"]["operational"] - short["cost_seconds"]["operational"]
    slope = long["reference_update_seconds"] - short["reference_update_seconds"]
    lo = short["input_updates"]
    hi = long["input_updates"]
    x = [0, lo, hi]
    y = [c0 + updates * slope for updates in x]
    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    neutral = METHOD_COLORS["default"]
    violet = METHOD_COLORS["horizon"]
    ax.axhline(0, color=neutral, linewidth=1, linestyle="--")
    if slope and 0 < (crossover := -c0 / slope) < hi:
        ax.axvline(crossover, color=neutral, linewidth=1, linestyle=":")
        ax.annotate(
            f"Equal projected cost\n{crossover:.1f} updates",
            (crossover, 0),
            xytext=(9, 9),
            textcoords="offset points",
            fontsize="small",
        )
    ax.plot(x, y, color=violet, linewidth=2, linestyle=":")
    ax.scatter([lo, hi], y[1:], facecolors="white", edgecolors=violet, zorder=3)
    for updates, delta in zip([lo, hi], y[1:], strict=True):
        ax.annotate(
            f"{delta:+.1f} s at {updates:,}",
            (updates, delta),
            xytext=(9 if updates == lo else -9, 10),
            textcoords="offset points",
            horizontalalignment="left" if updates == lo else "right",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    ax.set(
        xlabel="Future optimizer updates",
        ylabel="Projected time difference (s)",
        title=f"{hi:,} versus {lo:,} planned updates",
    )
    ax.margins(y=0.1)
    fig.savefig(output / "horizon-contrast.png")
    fig.savefig(output / "horizon-contrast.pdf")
    plt.close(fig)


def paired_blocks(paths):
    """Summarize independent final blocks within each compatible condition."""
    groups = defaultdict(list)
    for path in paths:
        value = read(path)
        protocol = value["protocol"]
        if protocol.get("pilot") is not False or not protocol.get("matrix_sha256"):
            raise ValueError(f"Only declared final matrix blocks can be aggregated: {path}")
        workload = {
            key: v for key, v in protocol["workload"].items() if key not in {"seed", "data_path"}
        }
        identity = {
            key: protocol[key]
            for key in (
                "matrix_cell",
                "matrix_sha256",
                "source_identity",
                "controller_hashes",
                "data_file_sha256",
                "budget_bytes",
                "long_timed_steps",
            )
        }
        identity.update(workload=workload, hardware=value["hardware"])
        groups[digest(identity)].append((path, value, identity))
    summary = []
    for group in groups.values():
        identity = group[0][2]
        seeds = [value["protocol"]["workload"]["seed"] for _, value, _ in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError(
                "One independent final block per declared seed; retain extra attempts separately"
            )
        paired = defaultdict(list)
        availability = defaultdict(Counter)
        for _, block, _ in group:
            methods = {r["method"]: r for r in block["methods"]}
            for method, current in methods.items():
                availability[method][current["status"]] += 1
                for baseline in ("default", "recovery-on", "recovery-both"):
                    base = methods.get(baseline)
                    if (
                        method == baseline
                        or base is None
                        or current["status"] != "verified"
                        or base["status"] != "verified"
                    ):
                        continue
                    for key, complete in (
                        ("fresh_update_seconds", True),
                        ("reference_regret_percent", block["oracle_complete"]),
                        (
                            "search_process_seconds_observed",
                            current["search_cost_complete"] and base["search_cost_complete"],
                        ),
                        ("operational_seconds", True),
                        ("selected_certification_seconds", True),
                    ):
                        if complete and current[key] is not None and base[key] is not None:
                            paired[(method, baseline, key)].append(current[key] - base[key])
        summary.append(
            {
                "identity": identity,
                "seeds": seeds,
                "block_count": len(group),
                "complete_reference_count": sum(block["oracle_complete"] for _, block, _ in group),
                "status_counts": dict(availability),
                "inputs": [
                    {"path": str(path), "sha256": file_hash(path), "nodes": block["measured_nodes"]}
                    for path, block, _ in group
                ],
                "paired_differences": [
                    {
                        "method": method,
                        "baseline": baseline,
                        "metric": metric,
                        "n": len(samples),
                        "min": min(samples),
                        "median": statistics.median(samples),
                        "max": max(samples),
                        "values": samples,
                    }
                    for (method, baseline, metric), samples in sorted(paired.items())
                ],
            }
        )
    return {
        "groups": summary,
        "scope": "Paired independent block differences only, grouped by condition, data, source, controllers and hardware. Ranges are descriptive; no optimizer-update pseudoreplication.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", type=Path)
    modes.add_argument(
        "--aggregate",
        type=Path,
        nargs="+",
        help="Reviewed comparison JSON files from independent final matrix blocks",
    )
    modes.add_argument(
        "--horizon-decision",
        type=Path,
        help="Reviewed comparison JSON for a measured least-cost update horizon projection",
    )
    modes.add_argument(
        "--horizon-contrast",
        type=Path,
        nargs=2,
        metavar=("REFERENCE_RUN", "PEER_RUN"),
        help="Two matched raw runs with distinct horizon inputs and a complete first reference",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.horizon_contrast:
        comparison = horizon_contrast(*args.horizon_contrast)
        args.output.mkdir(parents=True, exist_ok=False)
        output = args.output / "horizon-contrast.json"
        atomic_json(output, comparison)
        plot_horizon_contrast(comparison, args.output)
        print(output)
        return
    if args.horizon_decision:
        comparison = read(args.horizon_decision)
        args.output.mkdir(parents=True, exist_ok=False)
        output = args.output / "horizon-decision.json"
        atomic_json(
            output,
            {
                "block_id": comparison["block_id"],
                "comparison_sha256": file_hash(args.horizon_decision),
                "scope": "Within-block projection using common reference latencies and measured costs. Intervals are inclusive, with null upper bound for an unlimited horizon.",
                "cost_scopes": horizon_decisions(comparison),
            },
        )
        print(output)
        return
    if args.aggregate:
        summary = paired_blocks(args.aggregate)
        args.output.mkdir(parents=True, exist_ok=False)
        atomic_json(args.output / "paired-blocks.json", summary)
        print(args.output / "paired-blocks.json")
        return
    if args.output.resolve().is_relative_to(args.run.resolve()):
        parser.error("Choose a new reviewed directory outside immutable raw evidence")
    result, reference = review(args.run)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "comparison.json", result)
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["methods"][0]))
        writer.writeheader()
        writer.writerows(result["methods"])
    if result["oracle_complete"]:
        plot_results(
            reference, args.output / "memory-throughput.png", result["protocol"]["budget_bytes"]
        )
        plot_comparison(result, args.output)
    if result.get("horizon_probe_trace", {}).get("probes"):
        plot_probe_trace(result, args.output)
    print(args.output / "comparison.json")


if __name__ == "__main__":
    main()
