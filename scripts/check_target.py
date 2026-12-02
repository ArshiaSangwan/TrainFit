#!/usr/bin/env python3
"""Pretrained Pythia gradient/checkpoint spot-check; separate from timing trials."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from trainfit.config import Candidate, Workload, load_config
from trainfit.data import load_packed
from trainfit.model import load_model, set_checkpointing
from trainfit.results import atomic_json, environment, utc_now
from trainfit.train import backward_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config")
    source.add_argument(
        "--recommendation",
        type=Path,
        help="Use the exported workload and check its exact selected candidate",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--microbatch", type=int, help="Also check this recommended microbatch")
    parser.add_argument("--checkpointing", action="store_true", help="Mode for --microbatch")
    args = parser.parse_args()
    output = (
        args.output
        or Path("results") / ("target-check-" + utc_now().replace(":", "-")) / "check.json"
    )
    if output.exists():
        raise FileExistsError("Preserve previous checks; choose a new output path")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if args.recommendation:
        if args.microbatch is not None or args.checkpointing:
            parser.error("--recommendation supplies both microbatch and checkpoint mode")
        rec = yaml.safe_load(args.recommendation.read_text())
        w = Workload(**rec["workload"])
        selected = Candidate(**rec["candidate"])
        args.microbatch, args.checkpointing = selected.microbatch_size, selected.checkpointing
        config_path = str(args.recommendation)
    else:
        config_path = args.config or "configs/pythia410m_cpu_smoke.yaml"
        w, _ = load_config(config_path)
    torch.manual_seed(w.seed)
    cases = [(1, False), (2, False), (1, True)]
    if args.microbatch is not None:
        Candidate(args.microbatch, args.checkpointing).accumulation(w)
        if (args.microbatch, args.checkpointing) not in cases:
            cases.append((args.microbatch, args.checkpointing))
    elif args.checkpointing:
        parser.error("--checkpointing requires --microbatch")
    if w.device == "cuda":
        from trainfit.worker import require_burst

        require_burst()
    data, manifest = load_packed(w, 1)
    inputs = torch.from_numpy(np.array(data[: w.effective_sequences])).to(w.device)
    model, meta = load_model(w, False)
    names = (
        "gpt_neox.layers.0.attention.query_key_value.weight",
        f"gpt_neox.layers.{len(model.gpt_neox.layers) - 1}.mlp.dense_4h_to_h.weight",
        "gpt_neox.final_layer_norm.weight",
    )
    reference = None
    rows = []
    for b, checkpoint in cases:
        model.zero_grad(set_to_none=True)
        set_checkpointing(model, checkpoint)
        calls = []
        hook = model.gpt_neox.layers[0].register_forward_pre_hook(
            lambda *_, calls=calls: calls.append(1)
        )
        loss, targets = backward_batch(model, inputs, inputs, b, w.precision)
        hook.remove()
        expected = (w.effective_sequences // b) * (2 if checkpoint else 1)
        assert len(calls) == expected
        gradients = {n: model.get_parameter(n).grad.detach().clone() for n in names}
        if reference is None:
            reference = (float(loss), gradients)
        metrics = {}
        passed = True
        for name, gradient in gradients.items():
            diff = gradient - reference[1][name]
            max_abs = float(diff.abs().max())
            relative_l2 = float(diff.norm() / reference[1][name].norm().clamp_min(1e-12))
            if w.precision == "bf16" and b != 1:
                # BF16 changes GEMM rounding with microbatch shape. Predeclared norm criterion.
                close = relative_l2 <= 0.05
            elif w.device == "cuda" and b != 1:
                # Large FP32 GPU reductions need a norm criterion, not a universal near-zero element test.
                close = relative_l2 <= 1e-3 and max_abs <= 1e-4
            else:
                close = torch.allclose(gradient, reference[1][name], atol=2e-6, rtol=2e-4)
            passed = passed and close
            metrics[name] = {
                "max_absolute_difference": max_abs,
                "relative_l2_difference": relative_l2,
                "passed": close,
            }
        loss_delta = abs(float(loss) - reference[0])
        loss_tolerance = 0.01 if w.precision == "bf16" and not checkpoint else 2e-5
        passed = passed and loss_delta <= loss_tolerance
        rows.append(
            {
                "microbatch": b,
                "checkpointing": checkpoint,
                "loss": float(loss),
                "valid_targets": targets,
                "first_block_forward_calls": len(calls),
                "gradient_metrics": metrics,
                "loss_absolute_difference": loss_delta,
                "loss_absolute_tolerance": loss_tolerance,
                "passed": bool(passed),
            }
        )
    passed = all(row["passed"] for row in rows)
    atomic_json(
        output,
        {
            "status": "passed" if passed else "failed",
            "environment": environment(),
            "workload": config_path,
            "workload_config": asdict(w),
            "precision": w.precision,
            "device": w.device,
            "initial_weights_sha256": meta["initial_weights_sha256"],
            "data_sha256": manifest["sha256"],
            "seq_len": w.seq_len,
            "effective_sequences": w.effective_sequences,
            "gradient_atol": 2e-6,
            "gradient_rtol": 2e-4,
            "cuda_fp32_microbatch_relative_l2_tolerance": 1e-3,
            "cuda_fp32_microbatch_max_absolute_tolerance": 1e-4,
            "tolerance_note": "CPU and same-microbatch checkpoint tests use elementwise closeness. CUDA FP32 microbatch tests use norm and absolute bounds to avoid unstable relative tests near zero; BF16 limit is not relaxed.",
            "bf16_microbatch_relative_l2_tolerance": 0.05,
            "scope": "Selected gradients on one fixed effective batch; no generalization claim",
            "rows": rows,
            "tested_candidates": [
                {"microbatch_size": b, "checkpointing": ckpt} for b, ckpt in cases
            ],
        },
    )
    print(output, "passed" if passed else "failed")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
