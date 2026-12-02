"""Choose the next fixed-workload probe by projected net training savings."""

import math
from dataclasses import asdict

from .config import Candidate, Workload

# Weak cold-start priors for FP32 single-GPU execution. Measured nearest
# neighbors recalibrate scale as soon as their timing or memory is available.
MICROSTEP_FRACTION = 0.30
CHECKPOINT_TIME_RATIO = 1.15
MEMORY_TRANSITION_FRACTION = 0.05


def _neighbor(target: Candidate, record: dict) -> tuple:
    measured = Candidate(**record["candidate"])
    return (
        measured.checkpointing != target.checkpointing,
        abs(math.log2(measured.microbatch_size / target.microbatch_size)),
        measured.name,
    )


def _latency_scale(candidate: Candidate) -> float:
    shape = (1 - MICROSTEP_FRACTION) + MICROSTEP_FRACTION / candidate.microbatch_size
    return shape * (CHECKPOINT_TIME_RATIO if candidate.checkpointing else 1)


def _activation_scale(candidate: Candidate, blocks: int) -> float:
    return candidate.microbatch_size / (math.sqrt(blocks) if candidate.checkpointing else 1)


def propose_probe(
    remaining: list[Candidate],
    observed: list[dict],
    ranked: list[dict],
    workload: Workload,
    budget: int,
    horizon: int,
) -> tuple[Candidate | None, dict]:
    """Use modeled values for probe scheduling and measured values for selection."""
    if not remaining:
        return None, {"reason": "all_candidates_measured"}
    if not ranked:
        # A measurement failure or an infeasible default must not terminate the
        # search while a legal feasible candidate might still exist.
        anchor = min(remaining, key=lambda c: (c.microbatch_size, c.checkpointing))
        return anchor, {"reason": "seek_feasible_incumbent", "candidate": asdict(anchor)}

    incumbent = ranked[0]
    memory = [
        r
        for r in observed
        if r["status"] in {"ok", "budget_exceeded"}
        and r.get("guard_peak_reserved_bytes")
        and r.get("model", {}).get("trainable_parameters")
        and r["model"].get("block_count")
    ]
    forecasts = []
    for c in remaining:
        timing = min(ranked, key=lambda r: _neighbor(c, r))
        relative = _latency_scale(c) / _latency_scale(Candidate(**timing["candidate"]))
        expected_update = timing["median_update_seconds"] * relative
        predicted_memory = None
        feasibility_weight = 1.0
        if memory:
            peer = min(memory, key=lambda r: _neighbor(c, r))
            old = Candidate(**peer["candidate"])
            blocks = peer["model"]["block_count"]
            reserve = peer["guard_peak_reserved_bytes"]
            # Persisted FP32 weights, gradients and two AdamW moment tensors.
            state = min(16 * peer["model"]["trainable_parameters"], reserve)
            ratio = _activation_scale(c, blocks) / _activation_scale(old, blocks)
            predicted_memory = state + (reserve - state) * ratio
            transition = MEMORY_TRANSITION_FRACTION * budget
            feasibility_weight = min(
                1.0,
                max(0.0, 0.5 + (budget - predicted_memory) / (2 * transition)),
            )
        steps = workload.warmup_steps + workload.timed_steps
        fixed_cost = max(
            0.0, timing["parent_wall_seconds"] - steps * timing["median_update_seconds"]
        )
        probe_cost = (
            fixed_cost
            + (workload.warmup_steps + feasibility_weight * workload.timed_steps) * expected_update
        )
        savings = (
            horizon
            * feasibility_weight
            * max(0.0, incumbent["median_update_seconds"] - expected_update)
        )
        forecasts.append(
            {
                "candidate": asdict(c),
                "timing_anchor": timing["trial_id"],
                "predicted_reserved_bytes": predicted_memory,
                "feasibility_weight": feasibility_weight,
                "predicted_update_seconds": expected_update,
                "predicted_probe_seconds": probe_cost,
                "projected_net_savings_seconds": savings - probe_cost,
            }
        )
    best = max(forecasts, key=lambda row: row["projected_net_savings_seconds"])
    decision = {"incumbent": incumbent["trial_id"], "forecasts": forecasts}
    if best["projected_net_savings_seconds"] <= 0:
        return None, dict(decision, reason="no_positive_projected_savings")
    return Candidate(**best["candidate"]), dict(
        decision, reason="positive_projected_savings", candidate=best["candidate"]
    )
