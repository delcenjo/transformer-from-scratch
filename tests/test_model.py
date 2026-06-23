import pytest
import torch

from chartransformer.data import get_batch
from chartransformer.model import GPT, GPTConfig


def small_config(**overrides):
    base = dict(vocab_size=16, block_size=8, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    base.update(overrides)
    return GPTConfig(**base)


def test_forward_shapes():
    config = small_config()
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (2, config.block_size))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, config.block_size, config.vocab_size)
    assert loss.ndim == 0


def test_attention_is_causal():
    # Changing the last token must not affect the logits at earlier positions.
    config = small_config()
    model = GPT(config).eval()
    idx = torch.randint(0, config.vocab_size, (1, config.block_size))
    with torch.no_grad():
        base, _ = model(idx)
        changed_input = idx.clone()
        changed_input[0, -1] = (changed_input[0, -1] + 1) % config.vocab_size
        changed, _ = model(changed_input)
    assert torch.allclose(base[0, :-1], changed[0, :-1], atol=1e-5)


def test_n_embd_must_divide_n_head():
    with pytest.raises(ValueError):
        GPT(GPTConfig(vocab_size=10, n_head=3, n_embd=16))


def test_runs_without_positional_embeddings():
    config = small_config(use_position=False)
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (2, config.block_size))
    logits, _ = model(idx, idx)
    assert logits.shape == (2, config.block_size, config.vocab_size)


def test_generate_extends_sequence():
    config = small_config()
    model = GPT(config).eval()
    idx = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (1, 6)


def test_get_batch_shapes_and_shift():
    data = torch.arange(200)
    x, y = get_batch(data, block_size=4, batch_size=3)
    assert x.shape == (3, 4)
    assert y.shape == (3, 4)
    # y is x shifted by one position (next-token targets)
    assert torch.equal(x[:, 1:], y[:, :-1])
