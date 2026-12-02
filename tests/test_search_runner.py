"""Failure isolation and selection controls. Fabricated metrics here are unit fixtures only."""

import json
import sys
import time
from dataclasses import asdict, replace

import pytest
import yaml

from trainfit.config import Candidate, Workload, load_config
from trainfit.data import load_packed
from trainfit.results import atomic_json
from trainfit.runner import run_trial
from trainfit.search import break_even, rank


def test_config_validation_and_reload(tmp_path):
    w = Workload()
    assert Candidate(2).accumulation(w) == 8
    for value in (0, -1, 3, 32, True):
        with pytest.raises(ValueError):
            Candidate(value).accumulation(w)
    with pytest.raises(ValueError):
        replace(w, model_revision="main")
    with pytest.raises(ValueError):
        replace(w, learning_rate=float("nan"))
    p = tmp_path / "config.yaml"
    p.write_text(
        yaml.safe_dump(
            {"workload": asdict(w), "microbatches": [1, 2], "checkpoint_modes": [False, True]}
        )
    )
    restored, candidates = load_config(p)
    assert restored == w and len(candidates) == 4


def fixture_result(status="ok", reserved=10, seconds=2):
    return {
        "status": status,
        "guard_peak_reserved_bytes": reserved,
        "median_update_seconds": seconds,
        "workload": {"device": "cuda"},
        "workload_evidence_id": "unit-fixture",
        "environment": {
            "gpu_name": "unit-fixture",
            "gpu_total_bytes": 100,
            "software": {},
            "source_sha256": "unit-fixture",
            "cuda_runtime": "unit-fixture",
            "cuda_environment": {},
        },
    }


def test_reserved_budget_filter_ranking_and_break_even():
    good, best = fixture_result(), fixture_result(reserved=20, seconds=1)
    failed = [fixture_result(status=s, seconds=0.1) for s in ("oom", "failed", "timeout")]
    over = fixture_result(reserved=21, seconds=0.1)
    assert rank([good, best, over, *failed], 20) == [best, good]
    different = fixture_result()
    different["workload_evidence_id"] = "another-input-order"
    with pytest.raises(ValueError):
        rank([good, different], 20)
    assert break_even(10, 2, 1) == 10
    assert break_even(10, 1, 1) is None
    assert break_even(10, 1, 2) is None


def test_margin_promotion_preserves_close_or_variable_candidates_and_original_policy():
    from trainfit.search import promotion_candidates

    def result(b, seconds, mad=0):
        return dict(
            fixture_result(seconds=seconds), candidate=asdict(Candidate(b)), update_seconds_mad=mad
        )

    best, close, default = result(4, 1), result(2, 1.02), result(1, 1.2)
    ranked = [best, close, default]
    assert promotion_candidates(ranked, 2, "top-k") == ranked
    assert promotion_candidates(ranked, 2, "margin") == [best, close]
    assert promotion_candidates([best, default], 2, "margin") == [best]
    variable = result(2, 1.2, 0.1)
    assert promotion_candidates([best, variable, default], 2, "margin") == [best, variable]
    assert promotion_candidates([], 2, "margin") == []
    with pytest.raises(ValueError, match="promotion_policy"):
        promotion_candidates(ranked, 2, "unknown")


@pytest.mark.parametrize(
    "horizon,probes,winner",
    [
        (50, [(1, False)], Candidate(1)),
        (1000, [(1, False), (4, True), (2, False)], Candidate(4, True)),
    ],
)
def test_horizon_search_changes_probe_schedule_and_exports_measured_choice(
    tmp_path, monkeypatch, horizon, probes, winner
):
    from trainfit import search

    workload = replace(Workload(), precision="fp32", timed_steps=3)
    candidates = [Candidate(b, k) for b in (1, 2, 4, 8, 16) for k in (False, True)]
    calls = []

    def measured(w, c, directory, *_args, **_kwargs):
        calls.append((c.microbatch_size, c.checkpointing))
        assert w.timed_steps == 10
        seconds, reserve = (3.43, 18_850_000_000) if c.checkpointing else (3.8, 18_300_000_000)
        status = "ok"
        if c == Candidate(2):
            status, seconds, reserve = "budget_exceeded", None, 20_190_000_000
        return dict(
            fixture_result(status=status, seconds=seconds, reserved=reserve),
            candidate=asdict(c),
            trial_id=directory.name,
            parent_wall_seconds=66,
            gradient_accumulation_steps=c.accumulation(w),
            model={"trainable_parameters": 1_010_000_000, "block_count": 16},
            evidence_path=str(directory / "result.json"),
        )

    monkeypatch.setattr(search, "run_trial", measured)
    monkeypatch.setattr(search, "plot_results", lambda *args: None)
    out = tmp_path / "horizon"
    summary = search.tune(
        workload,
        candidates,
        20_000_000_000,
        out,
        promotion_policy="horizon",
        horizon_updates=horizon,
    )
    assert calls == probes
    assert summary["status"] == "not_verified"
    assert summary["promoted_count"] == 0
    assert summary["cumulative_trial_wall_seconds"] == 66 * len(probes)
    assert summary["stop_reason"] == "no_positive_projected_savings"
    assert yaml.safe_load((out / "recommendation.yaml").read_text())["candidate"] == asdict(winner)
    discovery = json.loads((out / "probe-decisions.json").read_text())
    assert len(discovery) == len(probes) + 1


def test_horizon_search_continues_after_infeasible_incumbent():
    from trainfit.horizon import propose_probe

    next_candidate, reason = propose_probe(
        [Candidate(8), Candidate(1, True)],
        [dict(fixture_result(status="budget_exceeded"), candidate=asdict(Candidate(1)))],
        [],
        Workload(),
        20,
        20,
    )
    assert next_candidate == Candidate(1, True)
    assert reason["reason"] == "seek_feasible_incumbent"


@pytest.mark.parametrize(
    "kind", ["crash", "timeout", "deadline", "oom", "partial", "nonzero_success"]
)
def test_child_isolation(tmp_path, kind):
    directory = tmp_path / kind
    # These children test the real process runner, not the CUDA worker.
    script = "raise RuntimeError('intentional unit-test crash')"
    timeout = 10
    if kind in {"timeout", "deadline"}:
        script = "import time; time.sleep(10)"
        timeout = 0.15
    elif kind in {"oom", "partial", "nonzero_success"}:
        script = f"""
import json, pathlib, os
from trainfit.config import digest
p = pathlib.Path({str(directory)!r})
r = json.loads((p / 'config.json').read_text())
result = {{'request_hash': digest(r), 'status': {"oom" if kind == "oom" else "ok"!r}, 'pid': os.getpid(), 'workload':r['workload'], 'candidate':r['candidate']}}
(p / 'trial.json').write_text(json.dumps(result))
{"raise SystemExit(2)" if kind == "nonzero_success" else ""}
"""
    result = run_trial(
        Workload(),
        Candidate(1),
        directory,
        20,
        timeout if kind != "deadline" else 10,
        deadline_epoch=time.time() + 0.15 if kind == "deadline" else None,
        _command=[sys.executable, "-c", script],
    )
    assert result["status"] == {"timeout": "timeout", "deadline": "timeout", "oom": "oom"}.get(
        kind, "failed"
    )
    assert result["pid"] != __import__("os").getpid()
    assert (directory / "result.json").exists()
    # A later independent candidate starts and completes without the earlier error.
    next_result = run_trial(
        Workload(),
        Candidate(2),
        tmp_path / f"next-{kind}",
        20,
        _command=[sys.executable, "-c", "pass"],
    )
    assert next_result["status"] == "failed"  # missing sentinel is never successful
    with pytest.raises(FileExistsError):
        run_trial(Workload(), Candidate(1), directory, 20)
    expired = tmp_path / "expired"
    with pytest.raises(TimeoutError, match="no worker launched"):
        run_trial(Workload(), Candidate(1), expired, 20, deadline_epoch=time.time() - 1)
    assert not expired.exists()
    if kind == "oom":
        cached = run_trial(Workload(), Candidate(1), directory, 20, reuse_oom=True)
        assert cached["status"] == "oom" and cached["pid"] == result["pid"]


def test_atomic_json_and_reject_changed_data(tmp_path):
    p = tmp_path / "value.json"
    atomic_json(p, {"complete": True})
    assert json.loads(p.read_text()) == {"complete": True}
    with pytest.raises(ValueError):
        atomic_json(p, {"bad": float("nan")})
    assert json.loads(p.read_text()) == {"complete": True}
    assert not list(tmp_path.glob(".*.json.*"))
    import numpy as np

    from trainfit.results import file_hash

    tokens = tmp_path / "tokens.npy"
    np.save(tokens, np.zeros((32, 512), dtype=np.int64))
    w = replace(Workload(), data_path=str(tokens))
    meta = {
        "dataset_id": w.dataset_id,
        "dataset_config": w.dataset_config,
        "dataset_revision": w.dataset_revision,
        "tokenizer_id": w.model_id,
        "tokenizer_revision": w.model_revision,
        "seq_len": 512,
        "split": "train",
        "sequences": 32,
        "sha256": file_hash(tokens),
    }
    atomic_json(tokens.with_suffix(".manifest.json"), meta)
    data, _ = load_packed(w, 2)
    assert data.shape == (32, 512)
    with pytest.raises(ValueError, match="Insufficient"):
        load_packed(w, 3)
    np.save(tokens, np.ones((32, 512), dtype=np.int64))
    with pytest.raises(ValueError, match="SHA256"):
        load_packed(w, 2)


@pytest.mark.parametrize("policy", ["top-k", "margin"])
def test_staged_search_export_and_independent_verification(tmp_path, monkeypatch, policy):
    """Unit-only stand-in trials exercise orchestration; never publish them as experiments."""
    from trainfit import search

    calls = []

    def trial(w, c, directory, budget, timeout, *args, **kwargs):
        directory.mkdir()
        calls.append(directory.name)
        result = fixture_result(seconds=3 if c.microbatch_size == 1 else 2)
        result.update(
            trial_id=directory.name,
            candidate=asdict(c),
            workload=asdict(w),
            gradient_accumulation_steps=c.accumulation(w),
            parent_wall_seconds=1,
            evidence_path=str(directory / "result.json"),
            measured_update_seconds=[2, 2],
            useful_tokens_per_second=1,
            peak_allocated_bytes=5,
            peak_reserved_bytes=10,
        )
        atomic_json(directory / "result.json", result)
        return result

    monkeypatch.setattr(search, "run_trial", trial)
    monkeypatch.setattr(search, "plot_results", lambda *args: None)
    out = tmp_path / "search"
    summary = search.tune(
        Workload(),
        [Candidate(1), Candidate(2)],
        20,
        out,
        top_k=1,
        promotion_steps=10,
        promotion_policy=policy,
    )
    assert summary["status"] == "not_verified"
    assert summary["selected_trial"] == "promote-b2-ckpt0"
    assert ("promote-b1-ckpt0" in calls) == (policy == "top-k")
    assert summary["promotion_policy"] == policy
    if policy == "margin":
        assert summary["speedup"] is None  # never compare unequal short/long timing windows
    rec = yaml.safe_load((out / "recommendation.yaml").read_text())
    assert rec["gradient_accumulation_steps"] == 8
    assert rec["workload"]["timed_steps"] == 10
    validation = search.verify(out / "recommendation.yaml", tmp_path / "fresh")
    assert validation["status"] == "not_verified" and calls[-1] == "fresh"
    assert validation["performance_memory_verified"] is True
    assert validation["correctness"]["status"] == "not_provided"
    # Original recommendation remains explicitly unverified; derived copy holds validation evidence.
    assert yaml.safe_load((out / "recommendation.yaml").read_text())["status"] == "not_verified"
    assert (
        yaml.safe_load((tmp_path / "fresh/recommendation.yaml").read_text())["status"]
        == "not_verified"
    )


def test_no_feasible_candidate_never_exports_recommendation(tmp_path, monkeypatch):
    from trainfit import search

    def failed(w, c, directory, budget, timeout, **kwargs):
        return dict(
            fixture_result(status="oom"),
            candidate=asdict(c),
            trial_id=directory.name,
            parent_wall_seconds=1,
            evidence_path=str(directory / "result.json"),
        )

    monkeypatch.setattr(search, "run_trial", failed)
    monkeypatch.setattr(search, "plot_results", lambda *args: None)
    summary = search.tune(Workload(), [Candidate(1)], 20, tmp_path / "empty")
    assert summary["status"] == "no_feasible_candidate"
    assert not (tmp_path / "empty/recommendation.yaml").exists()


def test_accelerate_recovery_visits_only_batch_divisors():
    pytest.importorskip("accelerate")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("recovery", Path("scripts/recovery_baseline.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    attempts = []

    def attempt(batch_size):
        attempts.append((batch_size, 16 // batch_size))
        if batch_size > 4:
            raise RuntimeError("CUDA out of memory.")  # unit-only recovery signal
        return batch_size

    assert module.recover(16, attempt) == 4
    assert attempts == [(16, 1), (8, 2), (4, 4)]


def test_completed_budget_probe_is_reusable_but_never_a_timing_success(tmp_path):
    """Exercise the real child boundary and reject forged/incomplete negative probes."""
    from trainfit.runner import valid_budget_rejection, valid_success

    directory = tmp_path / "budget-probe"
    script = """
import json, pathlib, os, sys
from trainfit.config import digest
p = pathlib.Path(sys.argv[1])
q = json.loads((p / 'config.json').read_text())
w = q['workload']
r = dict(request_hash=digest(q), status='budget_exceeded', phase='completed',
         workload=w, candidate=q['candidate'], pid=os.getpid(),
         completed_optimizer_updates=w['warmup_steps'], timing_window_completed=False,
         budget_rejection_phase='after_warmup', measured_update_seconds=[],
         measured_prediction_tokens=0, median_update_seconds=None, useful_tokens_per_second=None,
         guard_peak_reserved_bytes=21, startup_peak_reserved_bytes=21,
         useful_prediction_tokens_per_update=w['effective_sequences']*(w['seq_len']-1),
         input_sequence_ids=dict(start_inclusive=0,end_exclusive=w['warmup_steps']*w['effective_sequences']),
         workload_evidence_id='unit-negative-probe')
(p / 'trial.json').write_text(json.dumps(r))
"""
    w, c = Workload(), Candidate(1)
    result = run_trial(
        w,
        c,
        directory,
        20,
        stop_on_budget_excess=True,
        _command=[sys.executable, "-c", script, str(directory)],
    )
    request = json.loads((directory / "config.json").read_text())
    assert result["status"] == "budget_exceeded"
    assert valid_budget_rejection(result, request)
    assert not valid_success(result, request)
    assert rank([result], 20) == []
    # An identical completed rejection reuses evidence; no child is started.
    cached = run_trial(
        w,
        c,
        directory,
        20,
        stop_on_budget_excess=True,
        _command=[sys.executable, "-c", "raise RuntimeError('must not run')"],
    )
    assert cached["pid"] == result["pid"]
    for field, value in (
        ("completed_optimizer_updates", 1),
        ("guard_peak_reserved_bytes", 20),
        ("median_update_seconds", 0.1),
        ("phase", "warmup"),
    ):
        assert not valid_budget_rejection(dict(result, **{field: value}), request)
    assert not valid_budget_rejection(result, dict(request, stop_on_budget_excess=False))
    with pytest.raises(ValueError, match="unprofiled CUDA"):
        run_trial(w, c, tmp_path / "profile", 20, profile=True, stop_on_budget_excess=True)


def test_verification_requires_matching_numerical_evidence_when_provided(tmp_path, monkeypatch):
    import copy

    from trainfit import search

    w, c = Workload(), Candidate(4, True)
    result = fixture_result()
    result.update(
        workload=asdict(w),
        candidate=asdict(c),
        evidence_path="unit-fixture",
        model={"initial_weights_sha256": "unit-weights"},
        data_manifest={"sha256": "unit-data"},
    )
    result["environment"]["gpu_capability"] = [8, 0]
    result["environment"]["execution_settings"] = {"sdpa_enabled": {"math": True, "flash": True}}
    rec = tmp_path / "recommendation.yaml"
    rec.write_text(
        yaml.safe_dump(
            {
                "workload": asdict(w),
                "candidate": asdict(c),
                "selected_result": result,
                "memory_budget_bytes": 20,
            }
        )
    )
    check = {
        "status": "passed",
        "workload_config": asdict(w),
        "data_sha256": "unit-data",
        "initial_weights_sha256": "unit-weights",
        "environment": copy.deepcopy(result["environment"]),
        "rows": [{"microbatch": 4, "checkpointing": True, "passed": True}],
    }
    for case in (
        "matching",
        "failed",
        "backend",
        "data",
        "weights",
        "source",
        "gpu",
        "missing_candidate",
        "other_microbatch",
        "other_checkpoint",
        "failed_candidate",
        "forced_math",
        "missing_settings",
    ):
        evidence = copy.deepcopy(check)
        if case == "failed":
            evidence["status"] = "failed"
        elif case == "backend":
            evidence["workload_config"]["attention_backend"] = "eager"
        elif case in {"data", "weights"}:
            evidence["data_sha256" if case == "data" else "initial_weights_sha256"] = "changed"
        elif case in {"source", "gpu"}:
            evidence["environment"]["source_sha256" if case == "source" else "gpu_name"] = "changed"
        elif case == "missing_candidate":
            evidence.pop("rows")
        elif case == "other_microbatch":
            evidence["rows"][0]["microbatch"] = 2
        elif case == "other_checkpoint":
            evidence["rows"][0]["checkpointing"] = False
        elif case == "failed_candidate":
            evidence["rows"][0]["passed"] = False
        elif case == "forced_math":
            evidence["environment"]["execution_settings"]["sdpa_enabled"]["flash"] = False
        elif case == "missing_settings":
            evidence["environment"].pop("execution_settings")
        p = tmp_path / f"{case}.json"
        atomic_json(p, evidence)
        out = tmp_path / f"fresh-{case}"

        def trial(*args, directory=out, **kwargs):
            directory.mkdir()
            return result

        monkeypatch.setattr(search, "run_trial", trial)
        verified = search.verify(rec, out, correctness_evidence=p)
        assert verified["performance_memory_verified"] is True
        assert verified["status"] == ("verified" if case == "matching" else "not_verified")
        assert verified["correctness"]["status"] == ("passed" if case == "matching" else "failed")
        assert len(verified["correctness"]["sha256"]) == 64
        assert verified["correctness"]["candidate_covered"] == (
            case
            not in {"missing_candidate", "other_microbatch", "other_checkpoint", "failed_candidate"}
        )
    # Old artifacts remain readable for review, but cannot certify a new recommendation.
    result["environment"].pop("execution_settings")
    check["environment"].pop("execution_settings")
    stored = yaml.safe_load(rec.read_text())
    stored["selected_result"] = result
    rec.write_text(yaml.safe_dump(stored))
    p = tmp_path / "legacy.json"
    atomic_json(p, check)
    legacy_out = tmp_path / "fresh-legacy"

    def legacy_trial(*args, **kwargs):
        legacy_out.mkdir()
        return result

    monkeypatch.setattr(search, "run_trial", legacy_trial)
    legacy = search.verify(rec, legacy_out, correctness_evidence=p)
    assert legacy["status"] == "not_verified"
    assert legacy["correctness"]["status"] == "passed"
    assert legacy["correctness"]["execution_settings_binding"] == "legacy_unrecorded"


def test_execution_settings_capture_scoped_dispatch():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from trainfit.results import execution_settings

    before = execution_settings()
    with sdpa_kernel(SDPBackend.MATH):
        forced = execution_settings()
        assert forced["sdpa_enabled"] == {
            "flash": False,
            "math": True,
            "mem_efficient": False,
            "cudnn": False,
        }
    assert execution_settings() == before
