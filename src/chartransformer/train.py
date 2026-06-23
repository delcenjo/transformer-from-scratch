"""Train the character-level model and save a checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import CharDataset, get_batch
from .model import GPT, GPTConfig

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "input.txt"
CHECKPOINT_PATH = Path(__file__).resolve().parents[2] / "checkpoints" / "model.pt"


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters=50):
    model.eval()
    out = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(iters=2000, block_size=128, batch_size=32, lr=3e-4, eval_every=200, seed=1337):
    torch.manual_seed(seed)
    dataset = CharDataset.from_file(DATA_PATH)
    train_data, val_data = dataset.split()

    config = GPTConfig(vocab_size=dataset.vocab_size, block_size=block_size)
    model = GPT(config)
    print(f"parameters: {model.num_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    for step in range(iters + 1):
        if step % eval_every == 0:
            losses = estimate_loss(model, train_data, val_data, block_size, batch_size)
            history.append({"step": step, **losses})
            print(f"step {step:>5}: train {losses['train']:.4f}  val {losses['val']:.4f}")
        x, y = get_batch(train_data, block_size, batch_size)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "config": config.__dict__,
         "stoi": dataset.stoi, "itos": dataset.itos},
        CHECKPOINT_PATH,
    )
    (CHECKPOINT_PATH.parent / "history.json").write_text(json.dumps(history, indent=2))
    print(f"saved checkpoint -> {CHECKPOINT_PATH}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train the character-level transformer.")
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    train(iters=args.iters, block_size=args.block_size, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
