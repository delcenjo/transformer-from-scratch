"""Generate text from a trained checkpoint."""

from __future__ import annotations

import argparse

import torch

from .model import GPT, GPTConfig
from .train import CHECKPOINT_PATH


def load_model(checkpoint_path=CHECKPOINT_PATH):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    itos = {int(k): v for k, v in checkpoint["itos"].items()}
    return model, itos


def generate(prompt="\n", max_new_tokens=400, temperature=1.0):
    model, itos = load_model()
    stoi = {v: k for k, v in itos.items()}
    idx = torch.tensor([[stoi.get(ch, 0) for ch in prompt]], dtype=torch.long)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature)[0]
    return "".join(itos[int(i)] for i in out)


def main():
    parser = argparse.ArgumentParser(description="Sample text from the trained model.")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    print(generate(args.prompt, args.tokens, args.temperature))


if __name__ == "__main__":
    main()
