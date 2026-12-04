#!/usr/bin/env python3
"""Summarize actual CUDA worker JSONs without combining different workloads."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_style import METHOD_COLORS, use_course_style

from trainfit.results import atomic_json
from trainfit.search import break_even, comparison_key, export_table, feasible


def plot_learning(root: Path, output: Path):
    protocol = json.loads((root / "protocol.json").read_text())
    comparison = json.loads((root / "comparison.json").read_text())
    runs = [
        json.loads((root / label / "result.json").read_text()) for label in ("default", "selected")
    ]
    if (
        any(
            r["status"] != "completed" or r["completed_optimizer_updates"] != protocol["updates"]
            for r in runs
        )
        or runs[0]["pid"] == runs[1]["pid"]
    ):
        raise ValueError("Learning plot requires two completed independent workers")
    for key in ("data_manifest", "validation_manifest"):
        if runs[0][key]["sha256"] != runs[1][key]["sha256"]:
            raise ValueError("Learning input identities differ")
    output.mkdir(parents=True, exist_ok=True)
    use_course_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained")
    steps = np.arange(1, protocol["updates"] + 1)
    colors = [METHOD_COLORS["default"], METHOD_COLORS["horizon"]]
    for run, label, color, style in zip(runs, ("Default", "Selected"), colors, ("-", "--")):
        axes[0].plot(steps, run["train_losses"], label=label, color=color, linestyle=style)
    axes[0].set(
        xlabel="Complete optimizer update",
        ylabel="Mean next-token loss",
        title="Training loss",
    )
    axes[0].legend(fontsize=8)
    delta = np.abs(np.asarray(runs[0]["train_losses"]) - np.asarray(runs[1]["train_losses"]))
    axes[1].plot(steps, delta, color=colors[1])
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[1].set(
        xlabel="Complete optimizer update",
        ylabel="Absolute training-loss difference",
        title=f"Largest difference {delta.max():.3g}",
    )
    if all(run.get("validation_history") for run in runs):
        for run, label, color, style in zip(runs, ("Default", "Selected"), colors, ("-", "--")):
            history = run["validation_history"]
            axes[2].plot(
                [r["optimizer_updates"] for r in history],
                [r["loss"] for r in history],
                label=label,
                color=color,
                linestyle=style,
                marker="o",
                markersize=4,
            )
        axes[2].set(xlabel="Complete optimizer update")
    else:
        x = np.arange(2)
        for i, (run, label, color) in enumerate(zip(runs, ("Default", "Selected"), colors)):
            axes[2].bar(
                x + (i - 0.5) * 0.3,
                [run["initial_validation_loss"], run["final_validation_loss"]],
                width=0.3,
                label=label,
                color=color,
            )
        axes[2].set(xticks=x, xticklabels=["Initial", "Final"])
    axes[2].set(
        ylabel="Held-out mean next-token loss",
        title=f"Held-out loss ({protocol['validation_sequences']} sequences)",
    )
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid()
        ax.title.set_fontsize(13)
    fig.suptitle(f"Paired FP32 training over {protocol['updates']} updates", weight="bold")
    fig.savefig(output / "learning-behavior.png")
    fig.savefig(output / "learning-behavior.pdf")
    plt.close(fig)
    print(output / "learning-behavior.png", comparison["within_declared_loss_bound"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--learning-run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--search", type=Path, help="Existing search evidence when resuming on another allocation"
    )
    p.add_argument("--exclude-dir", default="")
    args = p.parse_args()
    if args.learning_run:
        plot_learning(args.learning_run, args.output)
        return
    results = [
        json.loads(path.read_text())
        for path in args.run.rglob("result.json")
        if not args.exclude_dir or args.exclude_dir not in path.relative_to(args.run).parts
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    export_table(results, args.output / "all-trials.csv")
    search_dir = args.search or args.run / "search"
    search = json.loads((search_dir / "summary.json").read_text())
    recommendation = {}
    import yaml

    rec_path = search_dir / "recommendation.yaml"
    if rec_path.exists():
        recommendation = yaml.safe_load(rec_path.read_text())
    selected = recommendation.get("candidate")
    budget = search["memory_budget_bytes"]
    repeats = [
        r
        for r in results
        if (
            r["trial_id"].startswith(("promote-", "repeat-", "verify"))
            and "ablation-no-prune" not in Path(r["evidence_path"]).parts
            and feasible(r, budget)
        )
    ]
    grouped = {}
    for r in repeats:
        grouped.setdefault(
            (comparison_key(r), r["environment"]["hostname"], r.get("memory_budget_bytes")), []
        ).append(r)
    comparisons = []
    for group in grouped.values():
        default_runs = [
            r for r in group if r["candidate"] == {"microbatch_size": 1, "checkpointing": False}
        ]
        selected_runs = [r for r in group if r["candidate"] == selected]
        if not default_runs or not selected_runs:
            continue
        default_medians = [r["median_update_seconds"] for r in default_runs]
        selected_medians = [r["median_update_seconds"] for r in selected_runs]
        default_time = float(np.median(default_medians))
        selected_time = float(np.median(selected_medians))
        interval_overlap = max(min(default_medians), min(selected_medians)) <= min(
            max(default_medians), max(selected_medians)
        )
        comparisons.append(
            {
                "default_trial_ids": [r["trial_id"] for r in default_runs],
                "selected_trial_ids": [r["trial_id"] for r in selected_runs],
                "default_evidence": [r["evidence_path"] for r in default_runs],
                "selected_evidence": [r["evidence_path"] for r in selected_runs],
                "default_run_medians_seconds": default_medians,
                "selected_run_medians_seconds": selected_medians,
                "default_median_seconds": default_time,
                "selected_median_seconds": selected_time,
                "speedup": default_time / selected_time,
                "observed_run_ranges_overlap": interval_overlap,
                "break_even_updates": break_even(
                    search["cumulative_trial_wall_seconds"], default_time, selected_time
                ),
                "uncertainty": "Observed ranges only; small sample, not a confidence interval.",
            }
        )
    screen = [r for r in results if r["trial_id"].startswith("screen-") and feasible(r, budget)]
    if screen:
        workload = screen[0]["workload"]
        screen.sort(key=lambda r: r["candidate"]["microbatch_size"])
        fig, ax = plt.subplots(figsize=(6.6, 4), constrained_layout=True)
        for ckpt, label in ((False, "Checkpoint off"), (True, "Checkpoint on")):
            group = [r for r in screen if r["candidate"]["checkpointing"] == ckpt]
            x = [r["candidate"]["microbatch_size"] for r in group]
            y = [1000 * r["median_update_seconds"] for r in group]
            ax.plot(x, y, marker="o", label=label)
        ax.set(
            xlabel=f"Microbatch sequences (effective batch fixed at {workload['effective_sequences']})",
            ylabel="Median complete update (ms)",
            title=f"{workload['model_id'].split('/')[-1]}: {workload['precision'].upper()}/{workload['attention_backend']}, S={workload['seq_len']}",
        )
        ax.set_xscale("log", base=2)
        ax.legend()
        fig.savefig(args.output / "update-time.png", dpi=180)
        plt.close(fig)
    atomic_json(
        args.output / "evaluation.json",
        {
            "status": "measured",
            "comparison_groups": comparisons,
            "search": search,
            "trial_count": len(results),
            "note": "No cross-workload or cross-device ranking. Cold staging excluded from search cost.",
        },
    )
    print(args.output / "evaluation.json")


if __name__ == "__main__":
    main()
