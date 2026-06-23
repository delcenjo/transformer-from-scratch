"""Evaluate the validation perplexity of a trained checkpoint.

Perplexity is the exponential of the average per-token cross-entropy. It is only
comparable between models that use the same tokenizer, since a token means a
different amount of text under a character vocabulary than under a byte-pair one.
"""

from __future__ import annotations

import argparse
import math

import torch

from .data import encode_text, get_batch, load_text, split
from .generate import load
from .train import DATA_PATH


@torch.no_grad()
def perplexity(model, data, block_size, batch_size=32, iters=200):
    model.eval()
    losses = torch.zeros(iters)
    for k in range(iters):
        x, y = get_batch(data, block_size, batch_size)
        _, loss = model(x, y)
        losses[k] = loss.item()
    return math.exp(losses.mean().item())


def main():
    parser = argparse.ArgumentParser(description="Validation perplexity of a checkpoint.")
    parser.add_argument("--name", default="model")
    args = parser.parse_args()
    model, tokenizer = load(args.name)
    data = encode_text(load_text(DATA_PATH), tokenizer)
    _, val_data = split(data)
    value = perplexity(model, val_data, model.config.block_size)
    print(f"val perplexity ({tokenizer.config['type']}): {value:.2f}")


if __name__ == "__main__":
    main()
