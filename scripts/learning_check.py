#!/usr/bin/env python3
"""Fresh-process FP32 learning/held-out comparison, separate from tuning timings."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from trainfit.config import Candidate, Workload
from trainfit.data import load_packed
from trainfit.model import load_model
from trainfit.results import atomic_json, environment, file_hash, utc_now
from trainfit.train import optimizer_for, optimizer_update
from trainfit.worker import require_burst


def validation_tokens(w, count):
    path = Path(w.data_path).with_name("validation.npy")
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    expected = {
        "dataset_id": w.dataset_id,
        "dataset_revision": w.dataset_revision,
        "dataset_config": w.dataset_config,
        "tokenizer_id": w.model_id,
        "tokenizer_revision": w.model_revision,
        "seq_len": w.seq_len,
        "split": "validation",
    }
    if (
        any(manifest.get(k) != v for k, v in expected.items())
        or file_hash(path) != manifest["sha256"]
    ):
        raise ValueError("Held-out manifest/hash mismatch")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        data.dtype != np.int64
        or data.shape != (manifest["sequences"], w.seq_len)
        or len(data) < count
    ):
        raise ValueError("Held-out shape/count mismatch")
    return data[:count], manifest


def evaluate(model, data, device):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_targets = 0
    try:
        with torch.no_grad():
            for row in data:
                x = torch.from_numpy(np.array(row[None, :])).to(device)
                logits = model(input_ids=x, use_cache=False).logits
                total_loss += float(
                    F.cross_entropy(
                        logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                        x[:, 1:].reshape(-1),
                        reduction="sum",
                    ).item()
                )
                total_targets += x.size(1) - 1
    finally:
        model.train(was_training)
    return total_loss / total_targets


def worker(request, output):
    started = time.perf_counter()
    require_burst()
    w = Workload(**request["workload"])
    c = Candidate(**request["candidate"])
    if w.precision != "fp32":
        raise ValueError("This learning check is restricted to accepted FP32 workloads")
    torch.set_num_threads(2)
    torch.manual_seed(w.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train, manifest = load_packed(w, request["updates"])
    heldout, vm = validation_tokens(w, request["validation_sequences"])
    free, _ = torch.cuda.mem_get_info()
    budget = request["memory_budget_bytes"]
    if not 0 < budget <= free - int(w.headroom_gib * 2**30):
        raise ValueError("Learning budget exceeds free memory minus workload headroom")
    torch.cuda.reset_peak_memory_stats()
    model, meta = load_model(w, c.checkpointing)
    opt = optimizer_for(model, w.learning_rate, w.weight_decay)
    observed = environment()
    certified = request["certified_identity"]
    if (
        meta["initial_weights_sha256"] != certified["initial_weights_sha256"]
        or manifest["sha256"] != certified["data_sha256"]
        or vm["sha256"] != request["validation_sha256"]
        or any(observed.get(key) != value for key, value in certified["environment"].items())
    ):
        raise ValueError(
            "Learning worker differs from the certified workload or staged validation data"
        )
    result = {
        "status": "running",
        "pid": os.getpid(),
        "environment": observed,
        "workload": asdict(w),
        "candidate": asdict(c),
        "model": meta,
        "data_manifest": manifest,
        "validation_manifest": vm,
        "completed_optimizer_updates": 0,
        "train_losses": [],
        "elapsed_seconds": [],
        "validation_history": [],
        "train_peak_reserved_bytes": 0,
        "train_peak_allocated_bytes": 0,
        "initial_device_free_bytes": free,
        "validation_sequences": request["validation_sequences"],
        "input_sequence_ids": {
            "start_inclusive": 0,
            "end_exclusive": request["updates"] * w.effective_sequences,
        },
        "scope": "Short learning behavior on deterministic prefixes; not convergence/generalization equivalence",
    }

    def snapshot_memory():
        return torch.cuda.max_memory_reserved(), torch.cuda.max_memory_allocated()

    def validate(step):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss = evaluate(model, heldout, w.device)
        torch.cuda.synchronize()
        reserved, allocated = snapshot_memory()
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite held-out loss")
        result["validation_history"].append(
            {
                "optimizer_updates": step,
                "loss": loss,
                "perplexity": math.exp(loss),
                "seconds": time.perf_counter() - start,
                "useful_targets": len(heldout) * (w.seq_len - 1),
                "peak_reserved_bytes": reserved,
                "peak_allocated_bytes": allocated,
            }
        )
        if reserved > budget:
            raise RuntimeError("Held-out evaluation exceeded reserved allocator budget")
        return loss

    setup_reserved, setup_allocated = snapshot_memory()
    result["setup_peak_reserved_bytes"] = setup_reserved
    result["setup_peak_allocated_bytes"] = setup_allocated
    if setup_reserved > budget:
        raise RuntimeError("Model setup exceeded reserved allocator budget")
    result["initial_validation_loss"] = validate(0)
    for index in range(request["updates"]):
        torch.cuda.reset_peak_memory_stats()
        offset = index * w.effective_sequences
        x = torch.from_numpy(np.array(train[offset : offset + w.effective_sequences])).to(w.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss, targets = optimizer_update(model, opt, x, c.microbatch_size, w.precision)
        torch.cuda.synchronize()
        result["train_losses"].append(loss)
        result["elapsed_seconds"].append(time.perf_counter() - start)
        result["completed_optimizer_updates"] = index + 1
        result["useful_targets_per_update"] = targets
        reserved, allocated = snapshot_memory()
        result["train_peak_reserved_bytes"] = max(result["train_peak_reserved_bytes"], reserved)
        result["train_peak_allocated_bytes"] = max(result["train_peak_allocated_bytes"], allocated)
        if reserved > budget:
            result["status"] = "budget_exceeded"
            atomic_json(output / "result.json", result)
            return
        interval = request["validation_every"]
        if interval and (index + 1) % interval == 0 and index + 1 < request["updates"]:
            validate(index + 1)
        if (index + 1) % 5 == 0:
            atomic_json(output / "progress.json", result)
            atomic_json(Path(request["persistent_output"]) / "progress.json", result)
            print("LEARNING_UPDATE", index + 1, loss, flush=True)
    result["final_validation_loss"] = validate(request["updates"])
    for metric in ("reserved", "allocated"):
        key = f"peak_{metric}_bytes"
        result[key] = max(
            result[f"setup_{key}"],
            result[f"train_{key}"],
            *(v[key] for v in result["validation_history"]),
        )
    result["train_useful_targets"] = result["useful_targets_per_update"] * request["updates"]
    result["wall_seconds"] = time.perf_counter() - started
    result["budget_verified"] = result["peak_reserved_bytes"] <= request["memory_budget_bytes"]
    result["optimizer_steps"] = sorted({int(s["step"]) for s in opt.state.values()})
    result["status"] = (
        "completed"
        if result["budget_verified"] and result["optimizer_steps"] == [request["updates"]]
        else "failed"
    )
    atomic_json(output / "result.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recommendation", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--validation-sequences", type=int, default=8)
    p.add_argument(
        "--selected-only", action="store_true", help="Train only the verified recommendation"
    )
    p.add_argument(
        "--validation-every",
        type=int,
        default=0,
        help="Interior evaluation interval in updates; 0 evaluates only the endpoints",
    )
    p.add_argument("--timeout", type=float, default=240)
    p.add_argument(
        "--stop-epoch",
        type=float,
        help="Absolute work cutoff before the allocation recovery reserve",
    )
    p.add_argument("--worker", type=Path)
    args = p.parse_args()
    if args.worker:
        worker(json.loads(args.worker.read_text()), args.output)
        return
    if (
        args.updates < 1
        or args.validation_sequences < 1
        or args.validation_every < 0
        or not 0 < args.timeout < float("inf")
        or (args.stop_epoch is not None and not time.time() < args.stop_epoch < float("inf"))
    ):
        p.error("Positive update/count/timeout required")
    if args.recommendation is None:
        p.error("--recommendation is required in parent mode")
    rec = yaml.safe_load(args.recommendation.read_text())
    correctness = rec.get("verification", {}).get("correctness", {})
    if (
        rec["status"] != "verified"
        or correctness.get("status") != "passed"
        or correctness.get("execution_settings_binding") != "matched"
    ):
        raise ValueError(
            "Learning comparison requires a current-source numerically verified recommendation"
        )
    if environment()["source_sha256"] != rec["selected_result"]["environment"]["source_sha256"]:
        raise ValueError("Learning source differs from the verified recommendation")
    require_burst()
    w = Workload(**rec["workload"])
    _, train_manifest = load_packed(w, args.updates)
    _, val_manifest = validation_tokens(w, args.validation_sequences)
    timing = rec["selected_result"]
    if train_manifest["sha256"] != timing["data_manifest"]["sha256"]:
        raise ValueError("Learning data changed; certify the new manifest first")
    args.output.mkdir(parents=True, exist_ok=False)
    persistent = Path.home() / "TrainFit_evidence" / args.output.name
    persistent.mkdir(exist_ok=False)
    protocol = {
        "workload": rec["workload"],
        "updates": args.updates,
        "validation_sequences": args.validation_sequences,
        "validation_every": args.validation_every,
        "validation_sha256": val_manifest["sha256"],
        "controller_sha256": file_hash(__file__),
        "certified_identity": {
            "initial_weights_sha256": timing["model"]["initial_weights_sha256"],
            "data_sha256": train_manifest["sha256"],
            "environment": {
                key: timing["environment"][key]
                for key in (
                    "source_sha256",
                    "software",
                    "cuda_runtime",
                    "gpu_name",
                    "gpu_capability",
                    "gpu_total_bytes",
                    "cuda_environment",
                    "execution_settings",
                )
            },
        },
        "memory_budget_bytes": rec["memory_budget_bytes"],
        "selected": rec["candidate"],
        "loss_difference_tolerance": 1e-3,
        "scope": "Matched loss trajectories and held-out comparisons over the declared training prefix and update horizon",
        "utc": utc_now(),
    }
    atomic_json(args.output / "protocol.json", protocol)
    shutil.copy2(args.output / "protocol.json", persistent / "protocol.json")
    results = []
    candidates = [("selected", rec["candidate"])]
    if not args.selected_only:
        candidates.insert(0, ("default", asdict(Candidate(1, False))))
    for label, candidate in candidates:
        out = args.output / label
        out.mkdir()
        request = dict(protocol, candidate=candidate, persistent_output=str(persistent / label))
        atomic_json(out / "request.json", request)
        try:
            timeout = (
                min(args.timeout, args.stop_epoch - time.time())
                if args.stop_epoch
                else args.timeout
            )
            if timeout <= 0:
                raise subprocess.TimeoutExpired(__file__, timeout)
            with (out / "command.log").open("w") as log:
                completed = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--worker",
                        str(out / "request.json"),
                        "--output",
                        str(out),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            atomic_json(args.output / "failure.json", {"status": "timeout", "candidate": label})
            shutil.copytree(args.output, persistent, dirs_exist_ok=True)
            raise
        if completed.returncode or not (out / "result.json").exists():
            atomic_json(
                args.output / "failure.json",
                {"status": "failed", "candidate": label, "returncode": completed.returncode},
            )
            shutil.copytree(args.output, persistent, dirs_exist_ok=True)
            raise RuntimeError(f"Learning worker failed: {out}")
        result = json.loads((out / "result.json").read_text())
        if result["status"] != "completed":
            shutil.copytree(args.output, persistent, dirs_exist_ok=True)
            raise RuntimeError(f"Learning memory/update guard failed: {out}")
        results.append(result)
        shutil.copytree(args.output, persistent, dirs_exist_ok=True)
    if args.selected_only:
        print(args.output / "selected/result.json")
        return
    a, b = results
    if (
        a["pid"] == b["pid"]
        or a["model"]["initial_weights_sha256"] != b["model"]["initial_weights_sha256"]
        or a["data_manifest"]["sha256"] != b["data_manifest"]["sha256"]
        or a["validation_manifest"]["sha256"] != b["validation_manifest"]["sha256"]
    ):
        raise ValueError("Learning comparison identities differ")
    delta = max(abs(x - y) for x, y in zip(a["train_losses"], b["train_losses"], strict=True))
    validation_delta = abs(a["final_validation_loss"] - b["final_validation_loss"])
    matched_validation = []
    for default, selected in zip(a["validation_history"], b["validation_history"], strict=True):
        if (default["optimizer_updates"], default["useful_targets"]) != (
            selected["optimizer_updates"],
            selected["useful_targets"],
        ):
            raise ValueError("Held-out comparisons have different update indices or target counts")
        matched_validation.append(
            {
                "optimizer_updates": default["optimizer_updates"],
                "default_loss": default["loss"],
                "selected_loss": selected["loss"],
                "absolute_difference": abs(default["loss"] - selected["loss"]),
            }
        )
    atomic_json(
        args.output / "comparison.json",
        {
            "status": "completed",
            "max_absolute_train_loss_delta": delta,
            "final_heldout_loss_delta": validation_delta,
            "declared_loss_difference_tolerance": 1e-3,
            "within_declared_loss_bound": delta <= 1e-3 and validation_delta <= 1e-3,
            "default_final_validation_loss": a["final_validation_loss"],
            "selected_final_validation_loss": b["final_validation_loss"],
            "updates_per_run": args.updates,
            "validation_sequences": args.validation_sequences,
            "train_useful_targets_per_run": a["train_useful_targets"],
            "default_final_validation_perplexity": math.exp(a["final_validation_loss"]),
            "selected_final_validation_perplexity": math.exp(b["final_validation_loss"]),
            "matched_validation_history": matched_validation,
            "scope": protocol["scope"],
        },
    )
    shutil.copytree(args.output, persistent, dirs_exist_ok=True)
    print(args.output / "comparison.json")


if __name__ == "__main__":
    main()
