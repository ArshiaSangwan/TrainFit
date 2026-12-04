#!/usr/bin/env python3
"""Verify course experiment records and build portable tables and figures."""

import argparse
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path

import yaml
from analyze_results import plot_learning
from plot_style import METHOD_COLORS, METHOD_MARKERS, use_course_style
from review_final_block import review

from trainfit.config import Candidate, load_config
from trainfit.results import atomic_json, file_hash

LABEL = {
    "horizon": "TrainFit",
    "reference": "Exhaustive",
    "default": "Fixed default",
    "recovery-on": "Recovery on",
    "recovery-off": "Recovery off",
    "recovery-both": "Recovery both",
    "top-k": "Original shortlist",
}


def save_figure(fig, output, name):
    import matplotlib.pyplot as plt

    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}")
    plt.close(fig)


def verified(block):
    return [row for row in block["methods"] if row["status"] == "verified"]


def title(block):
    workload = block["protocol"]["workload"]
    model = workload["model_id"].split("pythia-")[1].upper()
    budget = block["protocol"]["budget_bytes"] / 1e9
    return f"{model}  /  {workload['seq_len']} tokens  /  {budget:g} GB"


def search_cost(blocks, output):
    import matplotlib.pyplot as plt

    upper = 1.17 * max(
        row["search_process_seconds_observed"] for block in blocks for row in verified(block)
    )
    fig, axes = plt.subplots(1, len(blocks), figsize=(12, 5), sharex=True, layout="constrained")
    for ax, block in zip(axes, blocks, strict=True):
        rows = sorted(verified(block), key=lambda row: row["search_process_seconds_observed"])
        labels = [LABEL[row["method"]] for row in rows]
        seconds = [row["search_process_seconds_observed"] for row in rows]
        bars = ax.barh(labels, seconds, color=[METHOD_COLORS[row["method"]] for row in rows])
        ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=10)
        ax.set_title(title(block), loc="left", fontsize=12)
        ax.set_xlabel("Search process time (s)")
        ax.set_xlim(0, upper)
        ax.grid(axis="x")
        ax.invert_yaxis()
    fig.suptitle("Time spent choosing a configuration", weight="bold")
    save_figure(fig, output, "search-cost")


def memory_throughput(blocks, grids, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, len(blocks), figsize=(12, 5), layout="constrained")
    for ax, block, grid in zip(axes, blocks, grids, strict=True):
        selected = next(
            (row["candidate"] for row in verified(block) if row["method"] == "horizon"), None
        )
        for trial in grid:
            candidate = Candidate(**trial["candidate"])
            reserve = trial["guard_peak_reserved_bytes"] / 2**30
            throughput = trial["useful_tokens_per_second"]
            color = METHOD_COLORS["horizon" if candidate.name == selected else "reference"]
            ax.scatter(
                reserve,
                throughput,
                marker="s" if candidate.checkpointing else "o",
                s=95 if candidate.name == selected else 48,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        ax.axvline(
            block["protocol"]["budget_bytes"] / 2**30,
            color=METHOD_COLORS["default"],
            linestyle="--",
        )
        ax.set_xlabel("Peak reserved memory (GiB)")
        ax.set_title(title(block), fontsize=12)
        ax.grid()
    axes[0].set_ylabel("Useful prediction targets/s")
    keys = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=METHOD_COLORS["reference"],
            label="Checkpoint off",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            color=METHOD_COLORS["reference"],
            label="Checkpoint on",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=METHOD_COLORS["horizon"],
            label="TrainFit choice",
        ),
        Line2D([], [], linestyle="--", color=METHOD_COLORS["default"], label="Allocator limit"),
    ]
    fig.legend(handles=keys, loc="outside lower center", ncols=4, fontsize=10)
    fig.suptitle("Memory and throughput of verified reference settings", weight="bold")
    save_figure(fig, output, "memory-throughput")


def search_regret(blocks, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(blocks), figsize=(12, 5), layout="constrained")
    handles = {}
    for ax, block in zip(axes, blocks, strict=True):
        points = sorted(
            (row["search_process_seconds_observed"], row["reference_regret_percent"], row["method"])
            for row in verified(block)
            if row["reference_regret_percent"] is not None
        )
        smallest = float("inf")
        for cost, regret, method in points:
            color = METHOD_COLORS[method]
            handles[method] = ax.scatter(
                cost,
                regret,
                marker=METHOD_MARKERS[method],
                s=60,
                color=color,
                label=LABEL[method],
                zorder=3,
            )
            if regret < smallest:
                ax.scatter(
                    cost,
                    regret,
                    marker="o",
                    s=150,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1,
                    zorder=2,
                )
                smallest = regret
        ax.set_title(title(block), fontsize=12)
        ax.set_xlabel("Search process time (s)")
        ax.grid()
        ax.margins(x=0.10, y=0.12)
    axes[0].set_ylabel("Measured update latency regret (%)")
    fig.legend(handles=handles.values(), loc="outside lower center", ncols=3, fontsize=10)
    fig.suptitle("Search cost and configuration quality", weight="bold")
    save_figure(fig, output, "search-regret")


def horizon_cost(blocks, output):
    import matplotlib.pyplot as plt

    updates = [0, 100, 250, 500, 1000, 2000]
    fig, axes = plt.subplots(1, len(blocks), figsize=(12, 5), layout="constrained")
    methods = ("default", "reference", "recovery-on", "recovery-both", "horizon")
    handles = {}
    for ax, block in zip(axes, blocks, strict=True):
        rows = {row["method"]: row for row in verified(block)}
        if not block["oracle_complete"] or "reference" not in rows:
            ax.set_title(title(block), fontsize=12)
            ax.text(0.5, 0.5, "Reference incomplete", ha="center", transform=ax.transAxes)
            continue
        fastest = rows["reference"]["reference_update_seconds"]
        for method in methods:
            row = rows.get(method)
            if not row or row["reference_update_seconds"] is None:
                continue
            latency = row["reference_update_seconds"]
            cost = row["search_process_seconds_observed"]
            totals = [cost + h * (latency - fastest) for h in updates]
            (handles[method],) = ax.plot(
                updates,
                totals,
                color=METHOD_COLORS[method],
                linestyle=":",
                marker=METHOD_MARKERS[method],
                markersize=4,
                label=LABEL[method],
            )
        ax.set_xlabel("Future optimizer updates")
        ax.set_title(title(block), fontsize=12)
        ax.grid()
    axes[0].set_ylabel("Extra seconds above training at reference speed")
    fig.legend(
        handles=[handles[k] for k in methods if k in handles],
        loc="outside lower center",
        ncols=5,
        fontsize=10,
    )
    fig.suptitle("Projected search and training cost", weight="bold")
    save_figure(fig, output, "projected-cost")


def write_tables(blocks, manifest, output):
    metadata, rows = [], []
    for cell, block in zip(manifest["blocks"], blocks, strict=True):
        workload = block["protocol"]["workload"]
        metadata.append(
            {
                "cell": cell,
                "job_id": manifest["blocks"][cell]["job_id"],
                "workload": workload,
                "source_sha256": block["protocol"]["source_identity"],
                "packed_train_sha256": block["protocol"]["data_file_sha256"],
                "hardware": block["hardware"],
                "reference_complete": block["oracle_complete"],
                "reference_attempts": block["reference_trial_counts"],
            }
        )
        for row in block["methods"]:
            rows.append({"cell": cell, "job_id": metadata[-1]["job_id"]} | row)
    atomic_json(output / "measurement-metadata.json", metadata)
    atomic_json(output / "benchmarks.json", rows)
    with (output / "benchmarks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            row
            | {"attempt_status_counts": json.dumps(row["attempt_status_counts"], sort_keys=True)}
            for row in rows
        )


def verify_learning_worker(run, protocol, candidate):
    updates, sequences = protocol["updates"], protocol["validation_sequences"]
    interval = protocol["validation_every"] or updates
    validation_steps = [*range(0, updates, interval), updates]
    workload, certified = protocol["workload"], protocol["certified_identity"]
    step_targets = workload["effective_sequences"] * (workload["seq_len"] - 1)
    validation_targets = sequences * (workload["seq_len"] - 1)
    sequence_ids = {
        "start_inclusive": 0,
        "end_exclusive": updates * workload["effective_sequences"],
    }
    history = run["validation_history"]
    if (
        run["status"] != "completed"
        or not run["budget_verified"]
        or not 0 < run["peak_reserved_bytes"] <= protocol["memory_budget_bytes"]
        or run["completed_optimizer_updates"] != updates
        or run["optimizer_steps"] != [updates]
        or len(run["train_losses"]) != updates
        or len(run["elapsed_seconds"]) != updates
        or not all(0 < seconds < math.inf for seconds in run["elapsed_seconds"])
        or run["useful_targets_per_update"] != step_targets
        or run["train_useful_targets"] != step_targets * updates
        or run["input_sequence_ids"] != sequence_ids
        or run["workload"] != workload
        or run["candidate"] != candidate
        or run["model"]["initial_weights_sha256"] != certified["initial_weights_sha256"]
        or run["data_manifest"]["sha256"] != certified["data_sha256"]
        or run["validation_manifest"]["sha256"] != protocol["validation_sha256"]
        or any(run["environment"].get(k) != v for k, v in certified["environment"].items())
        or run["validation_sequences"] != sequences
        or [r["optimizer_updates"] for r in history] != validation_steps
        or any(r["useful_targets"] != validation_targets for r in history)
        or history[-1]["loss"] != run["final_validation_loss"]
        or not all(math.isfinite(x) for x in (*run["train_losses"], *(r["loss"] for r in history)))
    ):
        raise ValueError("Learning run differs from the declared workload or certification")


def review_learning(root):
    reference, selected = [
        json.loads((root / label / "result.json").read_text()) for label in ("default", "selected")
    ]
    protocol = json.loads((root / "protocol.json").read_text())
    comparison = json.loads((root / "comparison.json").read_text())
    verify_learning_worker(reference, protocol, asdict(Candidate(1)))
    verify_learning_worker(selected, protocol, protocol["selected"])
    if reference["pid"] == selected["pid"] or (
        reference["environment"]["hostname"] != selected["environment"]["hostname"]
    ):
        raise ValueError("Learning evidence requires independent workers on the same node")
    delta = max(
        abs(x - y) for x, y in zip(reference["train_losses"], selected["train_losses"], strict=True)
    )
    history = [
        {
            "optimizer_updates": a["optimizer_updates"],
            "default_loss": a["loss"],
            "selected_loss": b["loss"],
            "absolute_difference": abs(a["loss"] - b["loss"]),
        }
        for a, b in zip(
            reference["validation_history"], selected["validation_history"], strict=True
        )
    ]
    final_delta = history[-1]["absolute_difference"]
    bound = protocol["loss_difference_tolerance"]
    if (
        comparison["status"] != "completed"
        or comparison["updates_per_run"] != protocol["updates"]
        or comparison["validation_sequences"] != protocol["validation_sequences"]
        or comparison["declared_loss_difference_tolerance"] != bound
        or comparison["within_declared_loss_bound"] != (max(delta, final_delta) <= bound)
        or comparison["matched_validation_history"] != history
        or delta != comparison["max_absolute_train_loss_delta"]
        or final_delta != comparison["final_heldout_loss_delta"]
        or comparison["train_useful_targets_per_run"] != reference["train_useful_targets"]
    ):
        raise ValueError("Learning summary disagrees with raw losses or target counts")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = yaml.safe_load(args.manifest.read_text())
    blocks, grids = [], []
    sources = {}
    for case in manifest["blocks"].values():
        path = Path(case["evidence"])
        block, grid = review(path)
        workload, candidates = load_config(case["config"])
        if (
            block["protocol"]["source_identity"] != manifest["source_sha256"]
            or block["protocol"]["controller_hashes"] != manifest["controllers"]
            or block["protocol"]["workload"] != asdict(workload)
            or block["protocol"]["candidates"] != [asdict(candidate) for candidate in candidates]
            or block["protocol"]["budget_bytes"] != case["budget_gb"] * 1e9
            or block["protocol"]["order"] != case["methods"]
            or block["protocol"]["long_timed_steps"] != manifest["reference_updates"]
            or block["protocol"].get("horizon_updates") != case["horizon_updates"]
            or block["hardware"]["gpu_name"] != manifest["device"]
        ):
            raise ValueError(f"Raw evidence differs from the course manifest for {path.name}")
        blocks.append(block)
        grids.append(grid)
        sources[path.name] = {
            "protocol_sha256": file_hash(path / "protocol.json"),
            "method_ledger_sha256": file_hash(path / "methods.json"),
            "trial_sha256": block["trial_sha256"],
        }
    learning_path = Path(manifest["learning_evidence"])
    learning = review_learning(learning_path)
    sources[learning_path.name] = {
        name: file_hash(learning_path / name)
        for name in (
            "protocol.json",
            "default/result.json",
            "selected/result.json",
            "comparison.json",
        )
    }
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "sources.json", sources)
    atomic_json(args.output / "learning-comparison.json", learning)
    write_tables(blocks, manifest, args.output)
    use_course_style()
    search_cost(blocks, args.output)
    memory_throughput(blocks, grids, args.output)
    search_regret(blocks, args.output)
    horizon_cost(blocks, args.output)
    plot_learning(learning_path, args.output)


if __name__ == "__main__":
    main()
