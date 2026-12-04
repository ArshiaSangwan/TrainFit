#!/usr/bin/env python3
"""Compare a sampled real AdamW update in two isolated processes."""

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from trainfit.config import Candidate, Workload, digest
from trainfit.data import load_packed
from trainfit.model import load_model
from trainfit.results import atomic_json, environment, file_hash
from trainfit.train import optimizer_for, optimizer_update
from trainfit.worker import require_burst

# Fixed representative indices across three tensors. These are spot checks, not
# full-tensor tolerances or replacements for the selected gradient gate.
SAMPLE_COUNT = 128
BOUNDS = {"parameter": (1e-5, 2e-6), "exp_avg": (3e-3, 1e-5), "exp_avg_sq": (3e-3, 1e-5)}


def sample_tensor(tensor):
    flat = tensor.detach().reshape(-1)
    indices = (
        torch.linspace(0, flat.numel() - 1, min(SAMPLE_COUNT, flat.numel()), dtype=torch.float64)
        .to(torch.int64)
        .to(flat.device)
    )
    return flat.index_select(0, indices).cpu().tolist()


def worker(request, output):
    workload, candidate = Workload(**request["workload"]), Candidate(**request["candidate"])
    candidate.accumulation(workload)
    if workload.precision != "fp32":
        raise ValueError("This check is defined for FP32 only")
    if workload.device == "cuda":
        require_burst()
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(2)
    torch.manual_seed(workload.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    data, manifest = load_packed(workload, 1)
    model, meta = load_model(workload, candidate.checkpointing)
    optimizer = optimizer_for(model, workload.learning_rate, workload.weight_decay)
    inputs = torch.from_numpy(np.array(data[: workload.effective_sequences])).to(workload.device)
    loss, targets = optimizer_update(
        model, optimizer, inputs, candidate.microbatch_size, workload.precision
    )
    names = (
        "gpt_neox.layers.0.attention.query_key_value.weight",
        f"gpt_neox.layers.{len(model.gpt_neox.layers) - 1}.mlp.dense_4h_to_h.weight",
        "gpt_neox.final_layer_norm.weight",
    )
    samples = {}
    for name in names:
        parameter = model.get_parameter(name)
        state = optimizer.state[parameter]
        samples[name] = {
            "parameter": sample_tensor(parameter),
            "exp_avg": sample_tensor(state["exp_avg"]),
            "exp_avg_sq": sample_tensor(state["exp_avg_sq"]),
        }
    steps = sorted({int(s["step"]) for s in optimizer.state.values()})
    atomic_json(
        output,
        {
            "request_sha256": digest(request),
            "pid": os.getpid(),
            "workload": request["workload"],
            "candidate": request["candidate"],
            "loss": loss,
            "useful_targets": targets,
            "input_sequence_ids": [0, workload.effective_sequences],
            "optimizer_steps": steps,
            "initial_weights_sha256": meta["initial_weights_sha256"],
            "data_sha256": manifest["sha256"],
            "environment": environment(),
            "sample_count_per_tensor": SAMPLE_COUNT,
            "samples": samples,
            "guard_peak_reserved_bytes": torch.cuda.max_memory_reserved()
            if workload.device == "cuda"
            else None,
        },
    )


def compare(a, b, protocol):
    if a["pid"] == b["pid"]:
        raise ValueError("Optimizer checks must use independent workers")
    for key in (
        "workload",
        "initial_weights_sha256",
        "data_sha256",
        "useful_targets",
        "input_sequence_ids",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Optimizer check identities differ: {key}")
    for key in (
        "hostname",
        "source_sha256",
        "software",
        "cuda_runtime",
        "execution_settings",
        "cuda_environment",
        "gpu_name",
        "gpu_capability",
    ):
        if a["environment"].get(key) != b["environment"].get(key):
            raise ValueError(f"Optimizer check environments differ: {key}")
    if a["samples"].keys() != b["samples"].keys():
        raise ValueError("Different parameter samples")
    rows = []
    for name, tensors in a["samples"].items():
        for kind, (l2_bound, max_bound) in BOUNDS.items():
            x, y = np.asarray(tensors[kind]), np.asarray(b["samples"][name][kind])
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Invalid optimizer sample {name}.{kind}")
            diff = y - x
            relative_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(x), 1e-12))
            max_abs = float(np.max(np.abs(diff)))
            rows.append(
                {
                    "parameter": name,
                    "sample": kind,
                    "relative_l2": relative_l2,
                    "max_absolute": max_abs,
                    "passed": relative_l2 <= l2_bound and max_abs <= max_bound,
                }
            )
    memory = all(
        r["guard_peak_reserved_bytes"] is None
        or 0 < r["guard_peak_reserved_bytes"] <= protocol["memory_budget_bytes"]
        for r in (a, b)
    )
    one_step = a["optimizer_steps"] == b["optimizer_steps"] == [1]
    loss_delta = abs(a["loss"] - b["loss"])
    return {
        "status": "passed"
        if all(r["passed"] for r in rows) and memory and one_step and loss_delta <= 2e-5
        else "failed",
        "checks": rows,
        "memory_within_budget": memory,
        "one_step_each": one_step,
        "loss_absolute_delta": loss_delta,
        "scope": protocol["scope"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recommendation", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker.read_text()), args.output)
        return
    if args.recommendation is None or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("A recommendation and a positive finite timeout are required")
    rec = yaml.safe_load(args.recommendation.read_text())
    w = Workload(**rec["workload"])
    if w.device == "cuda":
        require_burst()
        if (
            rec.get("status") != "verified"
            or rec["verification"]["correctness"].get("execution_settings_binding") != "matched"
        ):
            raise ValueError("CUDA requires a current-source verified recommendation")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "workload": asdict(w),
        "memory_budget_bytes": rec.get("memory_budget_bytes"),
        "recommendation_sha256": file_hash(args.recommendation),
        "controller_sha256": file_hash(__file__),
        "bounds_relative_l2_max_abs": BOUNDS,
        "loss_abs_bound": 2e-5,
        "scope": "One optimizer update, 128 evenly spaced elements from first QKV, last MLP and final norm parameters and their AdamW moments",
    }
    atomic_json(args.output / "protocol.json", protocol)
    values = []
    for label, candidate in [("default", asdict(Candidate(1))), ("selected", rec["candidate"])]:
        out = args.output / label
        out.mkdir()
        req = dict(protocol, candidate=candidate)
        request = out / "request.json"
        result = out / "result.json"
        atomic_json(request, req)
        with (out / "command.log").open("w") as stream:
            subprocess.run(
                [sys.executable, __file__, "--worker", str(request), "--output", str(result)],
                check=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                env=dict(
                    os.environ,
                    HF_HUB_OFFLINE="1",
                    HF_DATASETS_OFFLINE="1",
                    CUBLAS_WORKSPACE_CONFIG=":4096:8",
                ),
            )
        value = json.loads(result.read_text())
        if value["request_sha256"] != digest(req):
            raise ValueError("Optimizer worker result does not match its request")
        if w.device == "cuda":
            selected = rec["selected_result"]
            if (
                value["initial_weights_sha256"] != selected["model"]["initial_weights_sha256"]
                or value["data_sha256"] != selected["data_manifest"]["sha256"]
                or any(
                    value["environment"].get(k) != selected["environment"].get(k)
                    for k in (
                        "source_sha256",
                        "software",
                        "cuda_runtime",
                        "gpu_name",
                        "gpu_capability",
                        "execution_settings",
                        "cuda_environment",
                    )
                )
            ):
                raise ValueError("Optimizer worker differs from certified evidence")
        values.append(value)
    report = compare(*values, protocol)
    atomic_json(args.output / "comparison.json", report)
    print(args.output / "comparison.json", report["status"])
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
