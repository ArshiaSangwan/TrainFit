"""One complete optimizer update with token-exact accumulation normalization."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F


def optimizer_for(model, learning_rate: float, weight_decay: float):
    return torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )


def backward_batch(
    model, inputs: torch.Tensor, labels: torch.Tensor, microbatch_size: int, precision: str = "fp32"
) -> tuple[torch.Tensor, int]:
    """Return detached mean loss; leave accumulated gradients for one optimizer step."""
    n = len(inputs)
    if microbatch_size < 1 or n % microbatch_size:
        raise ValueError("Microbatch must divide the effective batch")
    targets = (labels[:, 1:] != -100).sum()
    total = int(targets.item())
    if total == 0:
        raise ValueError("No valid next-token prediction targets")
    loss_sum = torch.zeros((), device=inputs.device, dtype=torch.float32)
    for start in range(0, n, microbatch_size):
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
        with ctx:
            logits = model(
                input_ids=inputs[start : start + microbatch_size], use_cache=False
            ).logits
            # GPT-NeoX predicts labels[t+1] from logits[t]. FP32 CE under both precision policies.
            loss = (
                F.cross_entropy(
                    logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                    labels[start : start + microbatch_size, 1:].reshape(-1),
                    reduction="sum",
                    ignore_index=-100,
                )
                / total
            )
        loss.backward()
        loss_sum += loss.detach().float()
        del logits, loss
    return loss_sum, total


def optimizer_update(
    model,
    optimizer,
    inputs: torch.Tensor,
    microbatch_size: int,
    precision: str = "fp32",
    labels: torch.Tensor | None = None,
) -> tuple[float, int]:
    optimizer.zero_grad(set_to_none=True)
    loss, targets = backward_batch(
        model, inputs, inputs if labels is None else labels, microbatch_size, precision
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss")
    # Norm with infinite max leaves finite gradients unchanged, rejects NaN/Inf before AdamW.
    # This validation pass is part of every measured complete update.
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), float("inf"), error_if_nonfinite=True, foreach=False
    )
    optimizer.step()
    return float(loss.item()), targets
