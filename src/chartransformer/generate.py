"""Generate text from a trained checkpoint."""

from __future__ import annotations

import argparse

import torch

from .model import GPT, GPTConfig
from .tokenizer import tokenizer_from_config
from .train import CHECKPOINT_DIR


def load(out_name="model"):
    checkpoint = torch.load(CHECKPOINT_DIR / f"{out_name}.pt", map_location="cpu")
    model = GPT(GPTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tokenizer = tokenizer_from_config(checkpoint["tokenizer"])
    return model, tokenizer


def generate(prompt="\n", max_new_tokens=400, temperature=1.0, out_name="model"):
    model, tokenizer = load(out_name)
    ids = tokenizer.encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature)[0]
    return tokenizer.decode(out.tolist())


def main():
    parser = argparse.ArgumentParser(description="Sample text from a checkpoint.")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--name", default="model")
    args = parser.parse_args()
    print(generate(args.prompt, args.tokens, args.temperature, args.name))


if __name__ == "__main__":
    main()
