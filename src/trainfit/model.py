"""Native GPT-NeoX full-parameter adapter, FP32 master weights in all workloads."""

import hashlib

import torch
from transformers import AutoModelForCausalLM

from .config import Workload


def set_checkpointing(model: torch.nn.Module, enabled: bool) -> dict:
    model.config.use_cache = False
    if enabled:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": True}
        )
    else:
        model.gradient_checkpointing_disable()
    layers = list(model.gpt_neox.layers)
    # Transformers 4.57 GPTNeoXLayer inherits GradientCheckpointingLayer.
    flags = [bool(layer.gradient_checkpointing) for layer in layers]
    if flags != [enabled] * len(layers):
        raise RuntimeError("Native checkpoint block coverage did not match requested mode")
    return {
        "implementation": "native GPTNeoXLayer non-reentrant; preserve_rng_state=True",
        "block_count": len(layers),
        "checkpointed_blocks": sum(flags),
    }


def state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(memoryview(value.detach().cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


def load_model(workload: Workload, checkpointing: bool):
    model = AutoModelForCausalLM.from_pretrained(
        workload.model_id,
        revision=workload.model_revision,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation=workload.attention_backend,
    )
    if model.config.model_type != "gpt_neox":
        raise ValueError("Expected the GPT-NeoX architecture")
    if any(getattr(model.config, key, 0) != 0 for key in ("hidden_dropout", "attention_dropout")):
        raise ValueError("Fixed-workload equivalence currently requires zero dropout")
    model.requires_grad_(True)
    metadata = set_checkpointing(model, checkpointing)
    metadata.update(
        initial_weights_sha256=state_digest(model),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        precision_policy="FP32 master weights/gradients/AdamW states; optional BF16 autocast",
        optimizer="torch.optim.AdamW; foreach=False; fused=False; betas=(0.9,0.999); eps=1e-8",
    )
    model.to(workload.device).train()
    return model, metadata
