"""Independent baseline/controller checks. All timing records here are synthetic unit fixtures."""

import importlib.util
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from trainfit.config import Candidate, Workload
from trainfit.results import atomic_json


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_random_policy_uses_seeded_unique_legal_pairs():
    order = script("research_evaluation").random_probe_order
    candidates = [Candidate(b, checkpoint) for b in (1, 2, 4, 8) for checkpoint in (False, True)]
    first = order(candidates, 0)
    assert first[0] == Candidate(1, False)
    assert len(first) == len(set(first)) == len(candidates)
    assert set(first) == set(candidates)
    assert order(list(reversed(candidates)), 0) == first
    assert order(candidates, 1) != first
    with pytest.raises(ValueError, match="unique legal candidates"):
        order([*candidates, candidates[0]], 0)


def test_ablation_changes_only_the_next_decision(monkeypatch):
    controller = script("research_evaluation")
    candidate = Candidate(2)
    record = {"median_update_seconds": 2}
    prediction = {
        "candidate": asdict(candidate),
        "projected_net_savings_seconds": -5,
        "feasibility_weight": 0.5,
        "predicted_update_seconds": 1.9,
    }
    calls = []
    monkeypatch.setattr(controller, "rank", lambda records, budget: records)

    def predict(remaining, observed, ranked, workload, budget, updates):
        calls.append((observed, ranked))
        return None, {"forecasts": [prediction], "reason": "no_positive_projected_savings"}

    monkeypatch.setattr(controller, "propose_probe", predict)
    choices = [
        controller.choose_horizon_variant([candidate], [record], Workload(), 20, 50, mode)[0]
        for mode in controller.HORIZON_VARIANTS
    ]
    assert choices == [None, candidate, None, candidate]
    assert calls == [
        ([record], [record]),
        ([record], [record]),
        ([], [record]),
        ([record], [record]),
    ]


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    w = replace(
        Workload(), precision="fp32", effective_sequences=8, data_path=str(tmp_path / "tokens")
    )
    Path(w.data_path).write_text("unit fixture, not training data")
    grid = [Candidate(b, ckpt) for b in (1, 2, 4, 8) for ckpt in (False, True)]
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"workload": asdict(w), "microbatches": [1, 2, 4, 8]}))
    attempts = []

    def trial(workload, candidate, directory, budget, timeout, **kwargs):
        directory.mkdir(parents=True)
        attempts.append((candidate, directory, workload, kwargs))
        fits = candidate.microbatch_size <= (4 if candidate.checkpointing else 1)
        result = {
            "trial_id": directory.name,
            "candidate": asdict(candidate),
            "workload": asdict(workload),
            "status": "ok" if fits else "budget_exceeded",
            "guard_peak_reserved_bytes": 10 if fits else budget + 1,
            "median_update_seconds": 2 if candidate.checkpointing else 4,
            "workload_evidence_id": "synthetic-unit-fixture",
            "parent_wall_seconds": 1,
            "evidence_path": str(directory / "result.json"),
            "environment": {
                "gpu_name": "unit",
                "gpu_total_bytes": 100,
                "software": {},
                "source_sha256": "unit",
                "cuda_runtime": "unit",
                "cuda_environment": {},
            },
        }
        atomic_json(directory / "result.json", result)
        return result

    return w, grid, config, attempts, trial


def test_successive_halving_charges_short_rejections_and_long_restarts(
    baseline, tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    halving = script("course_replay").successive_halving
    workload, grid, _, _, trial = baseline
    root = tmp_path / "halving"
    search = root / "top-k" / "search"
    methods = [{"method": "top-k", "status": "verified", "attempt_directory": str(search.parent)}]
    short, long = replace(workload, timed_steps=3), replace(workload, timed_steps=10)
    budget = 20
    restarts = {}
    for candidate in grid:
        result = trial(short, candidate, search / f"screen-{candidate.name}", budget, 30)
        atomic_json(search / f"screen-{candidate.name}" / "result.json", result)
        restarts[candidate] = trial(long, candidate, root / candidate.name, budget, 30) | {
            "parent_wall_seconds": 3
        }
    verified = {Candidate(1, True): 2}
    protocol = {"workload": asdict(short), "long_timed_steps": long.timed_steps}
    outcome = halving(root, methods, protocol, grid, restarts, verified, budget)
    assert outcome["short_attempts"] == 8
    assert outcome["long_attempts"] == 4
    assert outcome["short_search_seconds"] == 8
    assert outcome["total_search_seconds"] == 20
    assert outcome["long_rung"]["candidate"] == "b1-ckpt1"
    assert outcome["long_rung"]["status"] == "reference_accepted"
    assert len(outcome["short_trials_sha256"]) == len(grid)
    (search / "screen-b1-ckpt1" / "result.json").unlink()
    assert halving(root, methods, protocol, grid, restarts, verified, budget) is None


def test_random_time_charges_cutoff_without_ranking_partial_trial(baseline, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    replay = script("course_replay").random_time_outcome
    workload, _, _, _, trial = baseline
    anchor, rejected, slow = Candidate(1), Candidate(2), Candidate(4, True)
    order = [anchor, rejected, slow]
    trials = {c: trial(workload, c, tmp_path / c.name, 20, 30) for c in order}
    trials[slow]["parent_wall_seconds"] = 7
    accepted = {anchor: 4, slow: 2}
    result = replay(order, trials, accepted, 20, 5, 2)
    assert result["search_seconds"] == 5
    assert result["attempt_statuses"] == {"ok": 1, "budget_exceeded": 1}
    assert result["cutoff_process_seconds"] == 3
    assert result["candidate"] == anchor.name
    assert result["cutoff_candidate"] == slow.name
    refused = replay(order, {anchor: trials[anchor]}, accepted, 20, 2.5, 2)
    assert refused["search_seconds"] == 1
    assert refused["cutoff_candidate"] is None


def test_independent_manual_runs_fixed_subset_and_counts_failures(baseline, tmp_path, monkeypatch):
    _, _, config, attempts, trial = baseline
    module = script("reference_grid")
    monkeypatch.setattr(module, "run_trial", trial)
    monkeypatch.setattr(module, "plot_results", lambda *a: None)
    out = tmp_path / "manual"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reference_grid",
            "--config",
            str(config),
            "--output",
            str(out),
            "--manual-only",
            "--early-budget-rejection",
            "--seed",
            "123",
        ],
    )
    module.main()
    assert [c for c, *_ in attempts] == [
        Candidate(1),
        Candidate(4),
        Candidate(8),
        Candidate(8, True),
    ]
    assert all(w.seed == 123 and w.timed_steps == 10 for _, _, w, _ in attempts)
    result = json.loads((out / "summary.json").read_text())
    assert result["independent_manual_execution"] is True
    assert result["complete_reference_grid"] is False
    assert result["exhaustive_wall_seconds"] == 4
    assert result["best_result"]["candidate"] == asdict(Candidate(1))
    assert all(p.is_relative_to(out) for _, p, *_ in attempts)


def test_combined_recovery_is_independent_and_includes_both_failure_paths(
    baseline, tmp_path, monkeypatch
):
    _, _, config, attempts, trial = baseline
    module = script("recovery_baseline")
    monkeypatch.setattr(module, "run_trial", trial)
    out = tmp_path / "both"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recovery",
            "--config",
            str(config),
            "--output",
            str(out),
            "--memory-budget-gb",
            "20",
            "--both-checkpoint-modes",
        ],
    )
    module.main()
    assert [c for c, *_ in attempts] == [
        Candidate(8),
        Candidate(4),
        Candidate(2),
        Candidate(1),
        Candidate(8, True),
        Candidate(4, True),
    ]
    result = json.loads((out / "summary.json").read_text())
    assert result["wall_seconds"] == 6
    assert result["selected_result"]["candidate"] == asdict(Candidate(4, True))
    assert len(result["ranking_results"]) == 2
    assert len({str(p) for _, p, *_ in attempts}) == 6
    assert len({p.name for _, p, *_ in attempts}) == 6
    assert all(p.is_relative_to(out) for _, p, *_ in attempts)


def test_protocol_resume_binds_data_source_seed_order_and_controllers(baseline, tmp_path):
    w, grid, _, _, _ = baseline
    module = script("research_evaluation")
    methods = ["manual", "default", "recovery-both"]
    protocol = module.study_protocol(w, grid, 20_000_000_000, methods, 10, 180)
    atomic_json(tmp_path / "protocol.json", protocol)
    module.check_resume(tmp_path, protocol)
    for changed in [
        dict(protocol, order=list(reversed(methods))),
        dict(protocol, source_identity="changed"),
        dict(protocol, data_file_sha256="changed"),
    ]:
        with pytest.raises(ValueError, match="mismatch"):
            module.check_resume(tmp_path, changed)
    assert (
        module.study_protocol(replace(w, seed=123), grid, 20_000_000_000, methods, 10, 180)
        != protocol
    )
    for invalid in [["manual", "manual"], ["unknown"], []]:
        with pytest.raises(ValueError):
            module.study_protocol(w, grid, 20_000_000_000, invalid, 10, 180)
    assert not any(tmp_path.glob("**/result.json"))  # Protocol validation starts no workers.


def test_retry_cost_is_idempotent_and_unknown_tail_is_not_reported_as_complete(tmp_path):
    module = script("research_evaluation")
    old, new = tmp_path / "old", tmp_path / "retry"
    for p in [old / "ok", old / "partial", new]:
        p.mkdir(parents=True)
    atomic_json(old / "ok/config.json", {})
    atomic_json(old / "ok/result.json", {"parent_wall_seconds": 7})
    atomic_json(old / "partial/config.json", {})
    atomic_json(new / "attempt.json", {"previous_attempts": [str(old)]})
    row = {
        "method": "manual",
        "attempt_directory": str(new),
        "core_search_process_seconds": 11,
        "observed_warm_cache_operational_seconds": 20,
    }
    for _ in range(2):
        module.account_attempts(row)
        assert row["core_search_process_seconds"] == 18
        assert row["operational_cost_complete"] is False
        assert row["core_search_cost_complete"] is False
        assert row["observed_warm_cache_operational_seconds"] is None
        assert row["latest_attempt_operational_seconds"] == 20
        assert row["unaccounted_partial_trials"] == [str(old / "partial")]


def test_matrix_enforces_condition_seed_and_rotated_order():
    import argparse

    module = script("research_evaluation")
    args = argparse.Namespace(
        matrix=Path("configs/final_study.yaml"),
        cell="E1",
        pilot=False,
        config=None,
        memory_budget_gb=None,
        seed=123,
        methods=None,
        timed_steps=10,
        timeout=180,
        skip_extra_410m=False,
    )
    parser = argparse.ArgumentParser()
    binding = module.apply_matrix(args, parser)
    assert args.config == "configs/final/410m-512.yaml" and args.memory_budget_gb == 9
    assert args.methods == [
        "manual",
        "reference",
        "margin",
        "recovery-on",
        "recovery-both",
        "default",
        "top-k",
        "recovery-off",
    ]
    assert args.skip_extra_410m and binding["matrix_cell"] == "E1"
    args.memory_budget_gb = 20
    with pytest.raises(SystemExit) as exc:
        module.apply_matrix(args, parser)
    assert exc.value.code == 2


def test_projected_cost_distinguishes_crossover_dominance_and_missing_oracle():
    module = script("review_final_block")
    assert module.crossover(75, 2.5, 25, 3.0)["updates"] == 100
    assert module.crossover(75, 2.5, 25, 3.0)["horizon_seconds"]["100"] == {
        "method": 325,
        "baseline": 325,
    }
    assert module.crossover(75, 2.5, 25, 2.5)["status"] == "no_eventual_savings"
    assert module.crossover(0, 3.0, 25, 2.5)["status"] == "temporary_cost_advantage"
    assert module.crossover(25, 2.5, 25, 2.5)["status"] == "identical_projected_cost"
    assert module.crossover(25, None, 0, 3.0)["status"] == "unavailable"


def test_horizon_decisions_preserve_integer_ties_and_exclude_incomplete_costs():
    module = script("review_final_block")
    methods = [
        {
            "method": method,
            "status": status,
            "reference_update_seconds": latency,
            "search_process_seconds_observed": cost,
            "search_cost_complete": complete,
            "operational_seconds": cost if complete else None,
            "selected_certification_seconds": cost if complete else None,
        }
        for method, status, latency, cost, complete in [
            ("default", "verified", 3, 0, True),
            ("recovery-on", "verified", 2, 20, True),
            ("top-k", "verified", 2, 30, True),
            ("interrupted", "verified", 1, 5, False),
            ("failed", "not_run", None, None, False),
        ]
    ]
    block = {"oracle_complete": True, "methods": methods}
    decision = module.horizon_decisions(block)["search_process"]
    assert decision["intervals"] == [
        {"first_update_count": 0, "last_update_count": 19, "methods": ["default"]},
        {"first_update_count": 20, "last_update_count": 20, "methods": ["default", "recovery-on"]},
        {"first_update_count": 21, "last_update_count": None, "methods": ["recovery-on"]},
    ]
    assert decision["excluded_methods"] == {"interrupted": "incomplete_cost", "failed": "not_run"}
    assert (
        module.horizon_decisions(dict(block, oracle_complete=False))["operational"]["intervals"]
        == []
    )


def test_final_aggregate_pairs_seeds_excludes_pilot_and_incomplete_cost(tmp_path):
    module = script("review_final_block")
    base_protocol = {
        "pilot": False,
        "matrix_cell": "E2",
        "matrix_sha256": "unit",
        "source_identity": "unit",
        "controller_hashes": {},
        "data_file_sha256": "unit",
        "budget_bytes": 20,
        "long_timed_steps": 10,
    }
    inputs = []
    for seed, complete in [(42, True), (123, False)]:
        protocol = dict(base_protocol, workload={"seed": seed, "model_id": "unit"})
        default = {
            "method": "default",
            "status": "verified",
            "fresh_update_seconds": 3,
            "reference_regret_percent": 20,
            "search_process_seconds_observed": 0,
            "search_cost_complete": True,
            "operational_seconds": None,
            "selected_certification_seconds": None,
        }
        chosen = dict(
            default,
            method="manual",
            fresh_update_seconds=2.5,
            reference_regret_percent=0,
            search_process_seconds_observed=20,
            search_cost_complete=complete,
        )
        p = tmp_path / f"{seed}.json"
        atomic_json(
            p,
            {
                "protocol": protocol,
                "methods": [default, chosen],
                "oracle_complete": True,
                "hardware": {"gpu_name": "unit"},
                "measured_nodes": ["unit"],
            },
        )
        inputs.append(p)
    result = module.paired_blocks(inputs)["groups"][0]
    pairs = {r["metric"]: r for r in result["paired_differences"]}
    assert pairs["fresh_update_seconds"]["median"] == -0.5
    assert pairs["fresh_update_seconds"]["n"] == 2
    assert pairs["search_process_seconds_observed"]["n"] == 1
    with pytest.raises(ValueError, match="One independent"):
        module.paired_blocks([inputs[0], inputs[0]])
    record = json.loads(inputs[0].read_text())
    record["protocol"]["pilot"] = True
    atomic_json(inputs[0], record)
    with pytest.raises(ValueError, match="Only declared final"):
        module.paired_blocks(inputs)
