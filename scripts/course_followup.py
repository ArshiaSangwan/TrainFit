#!/usr/bin/env python3
"""Summarize matched live policies, horizon inputs and learning checks."""

import argparse
import csv
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path

import yaml
from course_results import review_learning, save_figure, verify_learning_worker
from plot_style import ABLATION_COLORS, METHOD_COLORS, METHOD_LABELS, use_course_style
from research_evaluation import choose_horizon_variant, random_probe_order
from review_final_block import review

from trainfit.config import Candidate, Workload
from trainfit.results import atomic_json, file_hash


def matched_pair(path):
    block, _ = review(path)
    protocol = block["protocol"]
    random_policy = protocol["random_policy"]
    candidates = [Candidate(**row) for row in protocol["candidates"]]
    order = random_probe_order(candidates, random_policy["seed"])
    expected = [asdict(c) for c in order[: random_policy["probe_limit"]]]
    plans = list(path.glob("random-k*/probe-order.json"))
    if len(plans) != 1 or json.loads(plans[0].read_text()) != expected:
        raise ValueError(f"Recorded random order differs from the protocol in {path.name}")
    actual = {
        Candidate(**json.loads(file.read_text())["candidate"]).name
        for file in plans[0].parent.glob("probe-*/result.json")
    }
    methods = {r["method"]: r for r in block["methods"]}
    a, b = methods["horizon"], methods["random-k"]
    if b["status"] == "verified" and actual != {Candidate(**r).name for r in expected}:
        raise ValueError(f"Random search did not measure its planned probes in {path.name}")
    both = a["status"] == b["status"] == "verified"
    return {
        "block": path.name,
        "protocol_sha256": file_hash(path / "protocol.json"),
        "workload_seed": protocol["workload"]["seed"],
        "policy_seed": random_policy["seed"],
        "methods": [a, b],
        "fresh_latency_reduction_percent": 100
        * (1 - a["fresh_update_seconds"] / b["fresh_update_seconds"])
        if both
        else None,
        "search_seconds_difference": a["search_process_seconds_observed"]
        - b["search_process_seconds_observed"]
        if both
        else None,
    }


def horizon_runs(paths):
    baseline = None
    values = []
    for path in paths:
        block, _ = review(path)
        protocol = block["protocol"]
        identity = [
            protocol[k]
            for k in (
                "workload",
                "source_identity",
                "controller_hashes",
                "data_file_sha256",
                "budget_bytes",
                "long_timed_steps",
            )
        ]
        identity.extend((block["hardware"], block["measured_nodes"]))
        if baseline is not None and baseline != identity:
            raise ValueError("Live horizon points must share workload, hardware and controller")
        baseline = identity
        method = next(r for r in block["methods"] if r["method"] == "horizon")
        trace = block["horizon_probe_trace"]
        if method["status"] != "verified":
            raise ValueError(f"Unverified horizon point in {path.name}")
        values.append(
            {
                "block": path.name,
                "protocol_sha256": file_hash(path / "protocol.json"),
                "updates": trace["horizon_updates"],
                "probes": len(trace["probes"]),
                "candidate": method["candidate"],
                "search_seconds": method["search_process_seconds_observed"],
                "warm_cache_seconds": method["operational_seconds"],
                "fresh_seconds_per_update": method["fresh_update_seconds"],
            }
        )
    return sorted(values, key=lambda row: row["updates"])


def human_choice(name):
    batch, checkpoint = name.removeprefix("b").split("-ckpt")
    return f"Microbatch {batch}, checkpoint " + ("on" if checkpoint == "1" else "off")


def compare_replicated_recovery(paths):
    identity = None
    samples = []
    for path in paths:
        block, _ = review(path)
        protocol = block["protocol"]
        workload = protocol["workload"]
        identity_keys = (
            "source_identity",
            "controller_hashes",
            "data_file_sha256",
            "budget_bytes",
            "long_timed_steps",
            "horizon_updates",
        )
        key = (
            [protocol[k] for k in identity_keys],
            {k: v for k, v in workload.items() if k != "seed"},
            block["hardware"],
        )
        if identity is not None and identity != key:
            raise ValueError("Recovery replications differ in workload or source")
        identity = key
        rows = {r["method"]: r for r in block["methods"]}
        samples.append(
            {
                "block": path.name,
                "protocol_sha256": file_hash(path / "protocol.json"),
                "seed": workload["seed"],
                "node": block["measured_nodes"],
                "reference_complete": block["oracle_complete"],
                "methods": rows,
            }
        )
    if len({r["seed"] for r in samples}) != len(samples):
        raise ValueError("Expected one recovery block per workload seed")
    changes = {}
    for baseline in ("default", "recovery-on", "recovery-both"):
        for cost in (
            "search_process_seconds_observed",
            "operational_seconds",
            "selected_certification_seconds",
        ):
            values = []
            for sample in samples:
                rows = sample["methods"]
                a, b = rows["horizon"], rows[baseline]
                if (
                    a["status"] == b["status"] == "verified"
                    and a[cost] is not None
                    and b[cost] is not None
                ):
                    values.append(a[cost] - b[cost])
            changes[f"{baseline}/{cost}"] = {
                "n": len(values),
                "values": values,
                "median": statistics.median(values) if values else None,
            }
    return {"blocks": samples, "paired_horizon_minus_baseline_seconds": changes}


def review_ablation(path):
    block, _ = review(path)
    protocol = block["protocol"]
    variant = protocol["horizon_variant"]
    method = block["methods"][0]
    evidence = {
        "variant": variant,
        "block": path.name,
        "horizon_updates": protocol["horizon_updates"],
        "protocol_sha256": file_hash(path / "protocol.json"),
        "hardware": block["hardware"],
        "measured_nodes": block["measured_nodes"],
        "method": method,
    }
    if method["status"] != "verified":
        return evidence
    directory = path / "horizon-ablation"
    log = directory / "probe-decisions.json"
    decisions = json.loads(log.read_text())
    remaining = [Candidate(**c) for c in protocol["candidates"]]
    observed = []
    workload = Workload(**(protocol["workload"] | {"timed_steps": protocol["long_timed_steps"]}))
    for index, actual in enumerate(decisions):
        choice, expected = choose_horizon_variant(
            remaining,
            observed,
            workload,
            protocol["budget_bytes"],
            protocol["horizon_updates"],
            variant,
        )
        if actual != expected:
            raise ValueError(f"Ablation forecast differs from its observed history in {path.name}")
        if choice is None:
            if index != len(decisions) - 1:
                raise ValueError(f"Ablation continued after stopping in {path.name}")
            break
        remaining.remove(choice)
        observed.append(
            json.loads((directory / f"probe-{choice.name}" / "result.json").read_text())
        )
    else:
        raise ValueError(f"No completed stopping decision in {path.name}")
    return evidence | {
        "decision_sha256": file_hash(log),
        "probes": [Candidate(**r["candidate"]).name for r in observed],
    }


def review_ablations(paths):
    excluded = {"block_id", "horizon_variant"}
    identities = []
    results = []
    for path in paths:
        protocol = json.loads((path / "protocol.json").read_text())
        result = review_ablation(path)
        identity = {k: v for k, v in protocol.items() if k not in excluded}
        identities.append((identity, result["hardware"], result["measured_nodes"]))
        results.append(result)
    if identities and any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("Live ablations must share the same comparison protocol")
    if len({row["variant"] for row in results}) != len(results):
        raise ValueError("Expected one live run per ablation variant")
    return results


def review_training_paths(spec):
    wall_path = Path(spec["wall_clock"])
    with wall_path.open(newline="") as stream:
        clock = list(csv.DictReader(stream))
    if [row["method"] for row in clock] != ["default", "horizon"]:
        raise ValueError("Expected two completed paths in default, TrainFit order")
    rows, training_runs = [], []
    previous_end, identity = 0, None
    for row in clock:
        method = row["method"]
        paths = spec[method]
        tuning, training = Path(paths["tuning"]), Path(paths["training"])
        block, _ = review(tuning)
        (measurement,) = block["methods"]
        protocol = json.loads((training / "protocol.json").read_text())
        result = json.loads((training / "selected/result.json").read_text())
        verify_learning_worker(result, protocol, protocol["selected"])
        fixed = {
            k: v for k, v in block["protocol"].items() if k not in {"order", "horizon_updates"}
        }
        learning = {k: v for k, v in protocol.items() if k not in {"selected", "utc"}}
        group = (fixed, learning, block["hardware"], block["measured_nodes"])
        if identity is not None and group != identity:
            raise ValueError("Tuning and productive training paths differ in fixed workload")
        identity = group
        rec = yaml.safe_load((tuning / method / "fresh-verify/recommendation.yaml").read_text())
        start, split, end = (
            int(row[k]) for k in ("start_epoch_ns", "training_start_epoch_ns", "end_epoch_ns")
        )
        train_time = (end - split) / 1e9
        if (
            measurement["method"] != method
            or measurement["status"] != "verified"
            or Candidate(**result["candidate"]).name != measurement["candidate"]
            or protocol["workload"] != rec["workload"]
            or protocol["memory_budget_bytes"] != fixed["budget_bytes"]
            or protocol["certified_identity"]["data_sha256"] != fixed["data_file_sha256"]
            or result["model"]["initial_weights_sha256"]
            != rec["selected_result"]["model"]["initial_weights_sha256"]
            or [result["environment"]["hostname"]] != block["measured_nodes"]
            or not previous_end < start < split < end
            or not 0 < result["wall_seconds"] <= train_time
            or not 0 <= measurement["operational_seconds"] <= (split - start) / 1e9
        ):
            raise ValueError(
                f"Training path does not match verification or its wall clock for {method}"
            )
        previous_end = end
        training_runs.append(result)
        rows.append(
            {
                "method": method,
                "candidate": measurement["candidate"],
                "search_process_seconds": measurement["search_process_seconds_observed"],
                "setup_and_tuning_seconds": (split - start) / 1e9,
                "training_path_seconds": train_time,
                "total_wall_seconds": (end - start) / 1e9,
                "median_training_update_seconds": statistics.median(result["elapsed_seconds"]),
                "optimizer_updates": protocol["updates"],
                "train_useful_targets": result["train_useful_targets"],
                "validation_sequences": protocol["validation_sequences"],
                "final_heldout_loss": result["final_validation_loss"],
                "peak_reserved_gib": result["peak_reserved_bytes"] / 2**30,
            }
        )
    a, b = training_runs
    if a["pid"] == b["pid"] or a["initial_validation_loss"] != b["initial_validation_loss"]:
        raise ValueError("Productive workers must start independently from the same held-out loss")
    heldout_delta = abs(a["final_validation_loss"] - b["final_validation_loss"])
    train_delta = max(abs(x - y) for x, y in zip(a["train_losses"], b["train_losses"], strict=True))
    return {
        "scope": "Matched warm-cache tuning, certification and productive training paths, including held-out evaluation and archive writes. Shared CPU data preparation is outside the timed paths.",
        "measured_paths": rows,
        "wall_clock_sha256": file_hash(wall_path),
        "final_heldout_loss_delta": heldout_delta,
        "max_absolute_train_loss_delta": train_delta,
        "within_learning_tolerance": max(heldout_delta, train_delta)
        <= protocol["loss_difference_tolerance"],
    }


def plot_horizons(live, replay, output, name):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
    color = METHOD_COLORS["horizon"]
    counts = {int(h): len(r["probes"]) for h, r in replay.items()}
    largest = max(4, *counts.values(), *(row["probes"] for row in live))
    x = sorted(counts)
    ax.plot(
        x,
        [counts[h] for h in x],
        marker="o",
        linestyle=":",
        markerfacecolor="white",
        color=color,
        label="Trace replay",
    )
    ax.scatter(
        [r["updates"] for r in live],
        [r["probes"] for r in live],
        marker="D",
        s=52,
        color=color,
        zorder=3,
        label="Live A100 runs",
    )
    for row in live:
        if row["updates"] not in (50, 250, 1000):
            continue
        ax.annotate(
            human_choice(row["candidate"]),
            (row["updates"], row["probes"]),
            xytext={50: (-8, 30), 250: (-48, 30), 1000: (4, 9)}[row["updates"]],
            textcoords="offset points",
            fontsize=9,
        )
    ax.set(
        xscale="log",
        xticks=x,
        xticklabels=[f"{h:,}" for h in x],
        yticks=range(1, largest + 1),
        ylim=(0.7, largest + 0.15),
        xlabel="Requested optimizer updates",
        ylabel="Probes measured",
    )
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=9)
    save_figure(fig, output, name)


def plot_random(pairs, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    labels = {"D1": "Pythia-1B at length 512", "E2": "Pythia-410M at length 1024"}
    for ax, (cell, rows) in zip(axes, pairs.items(), strict=True):
        for i, method in enumerate(("horizon", "random-k")):
            ax.plot(
                [str(r["workload_seed"]) for r in rows],
                [
                    r["methods"][i]["fresh_update_seconds"]
                    if r["methods"][i]["fresh_update_seconds"] is not None
                    else math.nan
                    for r in rows
                ],
                color=METHOD_COLORS[method],
                marker="D" if i == 0 else "o",
                label="TrainFit" if i == 0 else "Random search",
            )
        ax.set_title(labels[cell], fontsize=12)
        ax.set_xlabel("Workload seed")
        ax.grid(axis="y")
    axes[0].set_ylabel("Fresh seconds per optimizer update")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save_figure(fig, output, "random-paired-latency")


def plot_d1_cost(root, output):
    import matplotlib.pyplot as plt

    block, _ = review(root)
    rows = {r["method"]: r for r in block["methods"] if r["status"] == "verified"}
    methods = ("recovery-on", "horizon", "reference")
    costs = [rows[k]["search_process_seconds_observed"] for k in methods]
    if len({rows[k]["candidate"] for k in methods}) != 1:
        raise ValueError("D1 cost chart requires the same verified candidate")
    fig, ax = plt.subplots(figsize=(8.0, 3.0), layout="constrained")
    bars = ax.barh(
        [METHOD_LABELS[k] for k in methods],
        costs,
        color=[METHOD_COLORS[k] for k in methods],
        height=0.62,
    )
    ax.bar_label(bars, fmt="%.0f", padding=5, fontsize=12)
    ax.set(xlim=(0, 540), xlabel="Search process time (s)")
    ax.invert_yaxis()
    ax.grid(axis="x")
    save_figure(fig, output, "d1-search-cost")


def plot_ablations(rows, output):
    import matplotlib.pyplot as plt

    labels = {
        "full": "TrainFit",
        "no-feasibility-weight": "No feasibility weighting",
        "no-cost-term": "No probe cost term",
        "no-stopping": "No stopping rule",
    }
    verified = [row for row in rows if row["method"]["status"] == "verified"]
    if not verified:
        return
    seconds = [row["method"]["search_process_seconds_observed"] for row in verified]
    variants = [row["variant"] for row in verified]
    fig, ax = plt.subplots(figsize=(8.4, 3.4), layout="constrained")
    bars = ax.barh(
        [labels[v] for v in variants], seconds, color=[ABLATION_COLORS[v] for v in variants]
    )
    annotations = [
        f"{t:.0f} s | {len(row['probes'])} probes | {human_choice(row['method']['candidate'])}"
        for t, row in zip(seconds, verified, strict=True)
    ]
    ax.bar_label(bars, labels=annotations, padding=6, fontsize=8)
    ax.set(
        xlim=(0, max(seconds) * 1.95),
        xlabel="Observed search process time (s)",
        title=f"Search ablations at {verified[0]['horizon_updates']:,} planned updates",
    )
    ax.invert_yaxis()
    ax.grid(axis="x")
    save_figure(fig, output, "d1-live-ablations")


def plot_training_paths(comparison, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = comparison["measured_paths"]
    labels = ["Fixed default", "TrainFit"]
    colors = [METHOD_COLORS[r["method"]] for r in rows]
    setup = [r["setup_and_tuning_seconds"] for r in rows]
    training = [r["training_path_seconds"] for r in rows]
    total = [r["total_wall_seconds"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 3.1), layout="constrained")
    ax.barh(labels, setup, color=colors, alpha=0.38, height=0.58)
    bars = ax.barh(labels, training, left=setup, color=colors, height=0.58)
    ax.bar_label(bars, labels=[f"{t:.1f} s" for t in total], padding=6, fontsize=10)
    ax.set(
        xlim=(0, 1.15 * max(total)),
        xlabel="Elapsed time from tuning through training (s)",
        title=f"Pythia-410M over {rows[0]['optimizer_updates']:,} productive updates",
    )
    ax.invert_yaxis()
    ax.grid(axis="x")
    fig.legend(
        handles=[
            Patch(
                facecolor=METHOD_COLORS["default"],
                alpha=0.38,
                label="Setup, search and verification",
            ),
            Patch(facecolor=METHOD_COLORS["default"], label="Training and evaluation"),
        ],
        loc="outside lower center",
        ncols=2,
        fontsize=9,
    )
    save_figure(fig, output, "e2-tune-and-train")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = yaml.safe_load(args.manifest.read_text())
    study = yaml.safe_load(Path(spec["primary_study"]).read_text())
    replay_path = Path(spec["replay"])
    replay = json.loads(replay_path.read_text())["blocks"]
    pairs, horizons, learning = {}, {}, {}
    for key, block in spec["blocks"].items():
        if "paired" in block:
            pairs[key] = [matched_pair(Path(path)) for path in block["paired"]]
        horizons[key] = horizon_runs(list(map(Path, block["live_horizons"])))
        if "learning" in block:
            learning[key] = {
                Path(path).name: review_learning(Path(path)) for path in block["learning"]
            }
    recovery = (
        compare_replicated_recovery(list(map(Path, spec["recovery_replications"])))
        if "recovery_replications" in spec
        else None
    )
    ablations = review_ablations(list(map(Path, spec.get("live_ablations", []))))
    prior_ablations = review_ablations(list(map(Path, spec.get("prior_live_ablations", []))))
    realized = review_training_paths(spec["training_paths"]) if "training_paths" in spec else None
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(
        args.output / "followup.json",
        {
            "manifest_sha256": file_hash(args.manifest),
            "replay_sha256": file_hash(replay_path),
            "paired_live": pairs,
            "live_horizons": horizons,
            "learning": learning,
            "recovery_replications": recovery,
            "live_ablations": ablations,
            "prior_live_ablations": prior_ablations,
            "training_paths": realized,
        },
    )
    use_course_style()
    for case in ("D1", "E7"):
        if case in horizons:
            plot_horizons(
                horizons[case],
                replay[case]["horizon"],
                args.output,
                f"{case.lower()}-horizon-sensitivity",
            )
    plot_random(pairs, args.output)
    plot_d1_cost(Path(study["blocks"]["D1"]["evidence"]), args.output)
    plot_ablations(ablations, args.output)
    if realized:
        plot_training_paths(realized, args.output)


if __name__ == "__main__":
    main()
