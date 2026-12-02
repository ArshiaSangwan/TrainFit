"""One process, one candidate, one immutable completion JSON."""

import json
import os
import random
import statistics
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import Candidate, Workload, digest
from .data import load_packed
from .model import load_model
from .results import atomic_json, environment, execution_settings, utc_now
from .train import optimizer_for, optimizer_update


class IncompatibleError(RuntimeError):
    pass


class BudgetExceededAfterWarmup(RuntimeError):
    """Internal control flow for a measured, infeasible candidate."""


def require_burst() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise IncompatibleError("CUDA coursework requires an allocated NYU Burst Slurm job")
    if os.environ.get("SLURM_JOB_ACCOUNT") != "ece_gy_9143_b-2026fa":
        raise IncompatibleError("Incorrect/missing course Slurm account")
    if os.environ.get("SLURM_JOB_PARTITION") not in {"g2-standard-12", "c12m85-a100-1"}:
        raise IncompatibleError("Use an approved one-GPU Burst partition; never NYU Torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise IncompatibleError("Exactly one visible CUDA GPU is required")


def execute(request: dict, directory: Path) -> dict:
    start = time.perf_counter()
    workload = Workload(**request["workload"])
    candidate = Candidate(**request["candidate"])
    accumulation = candidate.accumulation(workload)
    result = {
        "schema_version": 1,
        "trial_id": directory.name,
        "request_hash": digest(request),
        "workload": asdict(workload),
        "workload_id": workload.identity,
        "candidate": asdict(candidate),
        "gradient_accumulation_steps": accumulation,
        "timestamp_utc": utc_now(),
        "pid": os.getpid(),
        "status": "failed",
        "completed_optimizer_updates": 0,
        "phase": "setup",
        "memory_budget_bytes": request.get("memory_budget_bytes"),
    }
    env = environment()
    atomic_json(directory / "environment.json", env)
    result["environment"] = env
    try:
        cuda = workload.device == "cuda"
        if cuda:
            require_burst()
            if workload.precision == "bf16" and not torch.cuda.is_bf16_supported():
                raise IncompatibleError("BF16 is not supported on the allocated GPU")
            free, total = torch.cuda.mem_get_info()
            result.update(
                initial_device_free_bytes=free,
                gpu_total_bytes=total,
                initial_device_used_bytes=total - free,
            )
            budget = request.get("memory_budget_bytes")
            safe = free - int(workload.headroom_gib * 2**30)
            if budget is not None and not 0 < budget <= safe:
                raise IncompatibleError(
                    f"Budget must be positive and <= observed free minus headroom ({safe} bytes)"
                )
        torch.set_num_threads(2)
        torch.manual_seed(workload.seed)
        random.seed(workload.seed)
        np.random.seed(workload.seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        # Capture controls after applying them, rather than process-start defaults.
        env["execution_settings"] = execution_settings()
        atomic_json(directory / "environment.json", env)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        updates = workload.warmup_steps + workload.timed_steps
        data, manifest = load_packed(workload, updates)
        result["data_manifest"] = manifest
        model, model_meta = load_model(workload, candidate.checkpointing)
        result["model"] = model_meta
        result["workload_evidence_id"] = digest(
            {
                "workload": asdict(workload),
                "data_sha256": manifest["sha256"],
                "initial_weights_sha256": model_meta["initial_weights_sha256"],
            }
        )
        optimizer = optimizer_for(model, workload.learning_rate, workload.weight_decay)
        result["setup_seconds"] = time.perf_counter() - start

        def sync():
            if cuda:
                torch.cuda.synchronize()

        def update(index):
            offset = index * workload.effective_sequences
            # Data transfer and host copy are included in full-update timing.
            batch = torch.from_numpy(np.array(data[offset : offset + workload.effective_sequences]))
            return optimizer_update(
                model,
                optimizer,
                batch.to(workload.device),
                candidate.microbatch_size,
                workload.precision,
            )

        result["phase"] = "warmup"
        warm_start = time.perf_counter()
        losses = []
        for index in range(workload.warmup_steps):
            loss, warmup_targets = update(index)
            losses.append(loss)
            result["completed_optimizer_updates"] += 1
        sync()
        result["warmup_seconds"] = time.perf_counter() - warm_start
        startup_allocated = torch.cuda.max_memory_allocated() if cuda else None
        startup_reserved = torch.cuda.max_memory_reserved() if cuda else None
        result.update(
            startup_peak_allocated_bytes=startup_allocated,
            startup_peak_reserved_bytes=startup_reserved,
        )
        if (
            cuda
            and request.get("stop_on_budget_excess")
            and request.get("memory_budget_bytes") is not None
            and startup_reserved > request["memory_budget_bytes"]
        ):
            # All warmup optimizer updates completed. Never assign a timing/throughput
            # to this negative memory probe or admit it to the feasible ranking.
            result.update(
                losses=losses,
                timing_window_completed=False,
                budget_rejection_phase="after_warmup",
                measured_update_seconds=[],
                measured_prediction_tokens=0,
                median_update_seconds=None,
                update_seconds_mad=None,
                useful_prediction_tokens_per_update=warmup_targets,
                useful_tokens_per_second=None,
                peak_allocated_bytes=None,
                peak_reserved_bytes=None,
                guard_peak_reserved_bytes=startup_reserved,
                input_sequence_ids={
                    "start_inclusive": 0,
                    "end_exclusive": workload.warmup_steps * workload.effective_sequences,
                },
            )
            raise BudgetExceededAfterWarmup("Startup reserved peak exceeded the allocator budget")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        result["phase"] = "measurement"
        times, counts = [], []
        for index in range(workload.warmup_steps, updates):
            sync()
            t0 = time.perf_counter()
            loss, tokens = update(index)
            sync()
            times.append(time.perf_counter() - t0)
            losses.append(loss)
            counts.append(tokens)
            result["completed_optimizer_updates"] += 1
        allocated = torch.cuda.max_memory_allocated() if cuda else None
        reserved = torch.cuda.max_memory_reserved() if cuda else None
        median = statistics.median(times)
        result.update(
            status="ok",
            timing_window_completed=True,
            completed_optimizer_updates=updates,
            losses=losses,
            measured_update_seconds=times,
            median_update_seconds=median,
            update_seconds_mad=statistics.median(abs(t - median) for t in times),
            useful_prediction_tokens_per_update=counts[0],
            measured_prediction_tokens=sum(counts),
            useful_tokens_per_second=sum(counts) / sum(times),
            peak_allocated_bytes=allocated,
            peak_reserved_bytes=reserved,
            startup_peak_allocated_bytes=startup_allocated,
            startup_peak_reserved_bytes=startup_reserved,
            guard_peak_reserved_bytes=max(startup_reserved, reserved) if cuda else None,
            input_sequence_ids={
                "start_inclusive": 0,
                "end_exclusive": updates * workload.effective_sequences,
            },
            notes=[
                "All FP32 master parameters trainable. Timings include copies, finite-gradient check and AdamW.",
                "Allocator guard is max startup/timed reserved; excludes non-PyTorch allocations.",
                "BF16 autocast only; TF32 disabled; deterministic algorithms enabled.",
            ],
        )
        if (
            cuda
            and request.get("memory_budget_bytes") is not None
            and result["guard_peak_reserved_bytes"] > request["memory_budget_bytes"]
        ):
            result["status"] = "budget_exceeded"
        if request.get("profile"):
            result["phase"] = "diagnostic"
            # Diagnostic extra update runs AFTER the ranking window; parent never ranks this trial.
            activities = [torch.profiler.ProfilerActivity.CPU]
            if cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(
                activities=activities, record_shapes=True, profile_memory=True, with_stack=False
            ) as prof:
                update(0)
                sync()
            prof.export_chrome_trace(str(directory / "diagnostic.trace.json"))
            (directory / "profile.txt").write_text(
                prof.key_averages().table(
                    sort_by="self_cuda_time_total" if cuda else "self_cpu_time_total", row_limit=25
                )
            )
            result["diagnostic_only"] = True
        result["phase"] = "completed"
    except BudgetExceededAfterWarmup as exc:
        result.update(status="budget_exceeded", phase="completed", error=str(exc))
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="oom", error=str(exc), traceback=traceback.format_exc())
    except IncompatibleError as exc:
        result.update(status="incompatible", error=str(exc))
    except Exception as exc:  # noqa: BLE001 - worker boundary must persist unexpected failures
        result.update(
            status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
        )
    if workload.device == "cuda" and torch.cuda.is_initialized():
        result["final_counter_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["final_counter_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    result.update(runtime_wall_seconds=time.perf_counter() - start, end_utc=utc_now())
    atomic_json(directory / "trial.json", result)
    return result


def main():
    directory = Path(sys.argv[1])
    request = json.loads((directory / "config.json").read_text())
    result = execute(request, directory)
    print(json.dumps({"trial_id": result["trial_id"], "status": result["status"]}), flush=True)
    return 0 if result["status"] in {"ok", "budget_exceeded"} else 1


if __name__ == "__main__":
    sys.exit(main())
