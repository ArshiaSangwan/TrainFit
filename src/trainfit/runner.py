"""Bounded child processes; never reuse an allocator or trust a partial success."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .config import Candidate, Workload, digest
from .results import atomic_json, file_hash


def source_identity() -> str:
    root = Path(__file__).parent
    return digest({p.name: file_hash(p) for p in sorted(root.glob("*.py"))})


def valid_success(result: dict, request: dict) -> bool:
    w = request["workload"]
    samples = result.get("measured_update_seconds", [])
    expected_tokens = w["effective_sequences"] * (w["seq_len"] - 1)
    return (
        result.get("status") in {"ok", "budget_exceeded"}
        and result.get("request_hash") == digest(request)
        and result.get("workload") == w
        and result.get("candidate") == request["candidate"]
        and result.get("completed_optimizer_updates") == w["warmup_steps"] + w["timed_steps"]
        and len(samples) == w["timed_steps"]
        and all(isinstance(s, (int, float)) and 0 < s < float("inf") for s in samples)
        and result.get("useful_prediction_tokens_per_update") == expected_tokens
        and bool(result.get("workload_evidence_id"))
        and isinstance(result.get("pid"), int)
        and result.get("timing_window_completed", True) is True
    )


def valid_budget_rejection(result: dict, request: dict) -> bool:
    """A completed negative memory probe is not a successful timing measurement."""
    w = request["workload"]
    budget = request.get("memory_budget_bytes")
    peak = result.get("guard_peak_reserved_bytes")
    return (
        request.get("stop_on_budget_excess") is True
        and request.get("profile") is False
        and w["device"] == "cuda"
        and isinstance(budget, int)
        and budget > 0
        and result.get("status") == "budget_exceeded"
        and result.get("budget_rejection_phase") == "after_warmup"
        and result.get("phase") == "completed"
        and result.get("request_hash") == digest(request)
        and result.get("workload") == w
        and result.get("candidate") == request["candidate"]
        and result.get("completed_optimizer_updates") == w["warmup_steps"]
        and result.get("timing_window_completed") is False
        and result.get("measured_update_seconds") == []
        and result.get("measured_prediction_tokens") == 0
        and result.get("median_update_seconds") is None
        and result.get("useful_tokens_per_second") is None
        and isinstance(peak, int)
        and peak > budget
        and result.get("startup_peak_reserved_bytes") == peak
        and result.get("useful_prediction_tokens_per_update")
        == w["effective_sequences"] * (w["seq_len"] - 1)
        and result.get("input_sequence_ids")
        == {"start_inclusive": 0, "end_exclusive": w["warmup_steps"] * w["effective_sequences"]}
        and bool(result.get("workload_evidence_id"))
        and isinstance(result.get("pid"), int)
    )


def run_trial(
    workload: Workload,
    candidate: Candidate,
    directory: Path,
    memory_budget_bytes: int | None,
    timeout: float = 900,
    profile: bool = False,
    *,
    stop_on_budget_excess: bool = False,
    reuse_oom: bool = False,
    deadline_epoch: float | None = None,
    _command: list[str] | None = None,
) -> dict:
    candidate.accumulation(workload)
    if not 0 < timeout < float("inf"):
        raise ValueError("Worker timeout must be positive and finite")
    if deadline_epoch is not None and not float("-inf") < deadline_epoch < float("inf"):
        raise ValueError("Worker deadline must be finite")
    if stop_on_budget_excess and (
        memory_budget_bytes is None or workload.device != "cuda" or profile
    ):
        raise ValueError("Early budget rejection requires an unprofiled CUDA trial and a budget")
    request = {
        "workload": asdict(workload),
        "candidate": asdict(candidate),
        "memory_budget_bytes": memory_budget_bytes,
        "profile": profile,
        "stop_on_budget_excess": stop_on_budget_excess,
        "source_identity": source_identity(),
        "data_file_sha256": file_hash(workload.data_path)
        if Path(workload.data_path).is_file()
        else None,
    }
    directory = directory.resolve()
    if (directory / "result.json").exists():
        previous = json.loads((directory / "result.json").read_text())
        if valid_success(previous, request) or valid_budget_rejection(previous, request):
            return previous
        if (
            reuse_oom
            and previous.get("status") == "oom"
            and previous.get("request_hash") == digest(request)
            and previous.get("workload") == request["workload"]
            and previous.get("candidate") == request["candidate"]
            and isinstance(previous.get("pid"), int)
        ):
            # Reuse the recorded failure, never promote it to a successful trial.
            return previous
        raise FileExistsError(
            f"Existing failed, partial or changed trial: use a new path: {directory}"
        )
    if directory.exists():
        raise FileExistsError(
            f"Unfinished trial directory: preserve it and use a new path: {directory}"
        )
    effective_timeout = (
        min(timeout, deadline_epoch - time.time()) if deadline_epoch is not None else timeout
    )
    if effective_timeout <= 0:
        raise TimeoutError("Study deadline reached; no worker launched")
    directory.mkdir(parents=True)
    atomic_json(directory / "config.json", request)
    start = time.perf_counter()
    status, error = None, None
    env = dict(
        os.environ,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
    )
    with (
        open(directory / "stdout.log", "w") as stdout,
        open(directory / "stderr.log", "w") as stderr,
    ):
        process = subprocess.Popen(
            _command or [sys.executable, "-m", "trainfit.worker", str(directory)],
            stdout=stdout,
            stderr=stderr,
            env=env,
            start_new_session=True,
        )
        try:
            process.wait(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            status, error = "timeout", f"Worker exceeded {effective_timeout} seconds"
    try:
        result = json.loads((directory / "trial.json").read_text())
        if not isinstance(result, dict):
            raise TypeError("Completion JSON must be an object")
        if result.get("request_hash") != digest(request):
            status, error = "failed", "Completion JSON does not match the request"
        elif result.get("status") in {"ok", "budget_exceeded"}:
            if process.returncode != 0 or not (
                valid_success(result, request) or valid_budget_rejection(result, request)
            ):
                status, error = "failed", "Incomplete success or inconsistent worker exit code"
        elif result.get("status") not in {"oom", "incompatible", "failed"}:
            status, error = "failed", "Unknown completion status"
    except (OSError, ValueError, TypeError):
        result = {
            "request_hash": digest(request),
            "workload": asdict(workload),
            "candidate": asdict(candidate),
            "pid": process.pid,
        }
        if status is None:
            status, error = "failed", "Worker exited without valid atomic completion JSON"
    if status:
        result.update(status=status, error=error)
    result.update(
        trial_id=directory.name,
        evidence_path=str(directory / "result.json"),
        worker_returncode=process.returncode,
        parent_wall_seconds=time.perf_counter() - start,
        diagnostic_only=profile,
    )
    atomic_json(directory / "result.json", result)
    mirror = os.environ.get("TRAINFIT_RESULTS_MIRROR")
    if mirror:
        destination = Path(mirror)
        if not destination.is_absolute() or not destination.parent.is_dir():
            raise ValueError(
                "TRAINFIT_RESULTS_MIRROR needs an absolute path under an existing persistent directory"
            )
        shutil.copytree(directory, destination / directory.name, dirs_exist_ok=True)
    return result
