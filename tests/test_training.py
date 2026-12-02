"""Actual GPT-NeoX operations, with small random weights. No GPU performance claims."""

import copy

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from trainfit.data import pack_tokens
from trainfit.model import set_checkpointing
from trainfit.train import backward_batch, optimizer_for, optimizer_update


def tiny():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    config = GPTNeoXConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=97,
        max_position_embeddings=32,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return GPTNeoXForCausalLM(config).train()


def test_packing_is_contiguous_and_ordered():
    chunks = [[0, 1, 2], [], [3, 4, 5, 6], [7, 8, 9]]
    a = pack_tokens(iter(chunks), 4, 10)
    np.testing.assert_array_equal(a, [[0, 1, 2, 3], [4, 5, 6, 7]])
    np.testing.assert_array_equal(pack_tokens(iter(chunks), 4, 1), a[:1])
    np.testing.assert_array_equal(pack_tokens(iter(chunks), 4, 10), a)
    with pytest.raises(ValueError):
        pack_tokens([[1]], 4, 1)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_loss_gradients_and_adamw_equivalence(checkpointing):
    full = tiny()
    accumulated = copy.deepcopy(full)
    set_checkpointing(full, False)
    set_checkpointing(accumulated, checkpointing)
    inputs = torch.randint(0, 97, (4, 12))
    labels = inputs.clone()
    # Unequal valid-target counts: mean(loss)/accumulation would be incorrect.
    labels[0, 5:] = -100
    labels[1, 8:] = -100
    hooks = []
    counter = []
    for block in accumulated.gpt_neox.layers:
        hooks.append(block.register_forward_pre_hook(lambda *_: counter.append(1)))
    loss_full, count_full = backward_batch(full, inputs, labels, 4)
    loss_accum, count_accum = backward_batch(accumulated, inputs, labels, 1)
    assert count_full == count_accum == int((labels[:, 1:] != -100).sum())
    torch.testing.assert_close(loss_full, loss_accum, atol=2e-6, rtol=2e-6)
    for a, b in zip(full.parameters(), accumulated.parameters(), strict=True):
        assert a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5)
    assert len(counter) == (16 if checkpointing else 8), "Checkpoint must actually recompute blocks"
    for hook in hooks:
        hook.remove()
    # Identical initial optimizer states, exactly one AdamW update each.
    for model in (full, accumulated):
        optimizer_for(model, 2e-5, 0.01).step()
    for a, b in zip(full.parameters(), accumulated.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)


def test_one_update_one_optimizer_step_and_nonfinite_rejected():
    model = tiny()
    opt = optimizer_for(model, 2e-5, 0.01)
    inputs = torch.randint(0, 97, (4, 12))
    loss, count = optimizer_update(model, opt, inputs, 1)
    assert np.isfinite(loss) and count == 44
    assert {int(s["step"]) for s in opt.state.values()} == {1}
    model.gpt_neox.embed_in.weight.data.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        optimizer_update(model, opt, inputs, 1)
    assert {int(s["step"]) for s in opt.state.values()} == {1}


def test_next_token_loss_matches_native_gpt_neox():
    model = tiny()
    inputs = torch.randint(0, 97, (4, 12))
    labels = inputs.clone()
    labels[0, 5:] = -100
    with torch.no_grad():
        native = model(input_ids=inputs, labels=labels, use_cache=False).loss
    measured, count = backward_batch(model, inputs, labels, 1)
    torch.testing.assert_close(measured, native, atol=2e-6, rtol=2e-6)
    assert count == 37


def test_heldout_evaluation_matches_native_loss_and_preserves_model_mode():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "learning_check", Path("scripts/learning_check.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tiny().eval()
    inputs = torch.randint(0, 97, (4, 12))
    with torch.no_grad():
        expected = float(model(input_ids=inputs, labels=inputs, use_cache=False).loss)
    observed = module.evaluate(model, inputs.numpy(), "cpu")
    assert observed == pytest.approx(expected, abs=2e-6)
    assert model.training is False
    assert all(p.grad is None for p in model.parameters())
