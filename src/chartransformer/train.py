"""Train the transformer and save a checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .data import encode_text, get_batch, load_text, split
from .model import GPT, GPTConfig
from .tokenizer import build_tokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "input.txt"
CHECKPOINT_DIR = ROOT / "checkpoints"


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters=100):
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


def train(
    tokenizer_kind="char",
    vocab_size=512,
    n_layer=4,
    n_head=4,
    n_embd=128,
    block_size=64,
    batch_size=32,
    lr=3e-4,
    iters=2000,
    eval_every=250,
    dropout=0.1,
    use_position=True,
    seed=1337,
    save=True,
    out_name="model",
    data_path=DATA_PATH,
    verbose=True,
):
    torch.manual_seed(seed)
    text = load_text(data_path)
    tokenizer = build_tokenizer(text, kind=tokenizer_kind, vocab_size=vocab_size)
    data = encode_text(text, tokenizer)
    train_data, val_data = split(data)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=block_size, n_layer=n_layer,
        n_head=n_head, n_embd=n_embd, dropout=dropout, use_position=use_position,
    )
    model = GPT(config)
    if verbose:
        print(f"tokenizer={tokenizer_kind} vocab={tokenizer.vocab_size} "
              f"tokens={len(data):,} params={model.num_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    for step in range(iters + 1):
        if step % eval_every == 0:
            losses = estimate_loss(model, train_data, val_data, block_size, batch_size)
            history.append({"step": step, **losses})
            if verbose:
                print(f"step {step:>5}: train {losses['train']:.4f}  val {losses['val']:.4f}")
        x, y = get_batch(train_data, block_size, batch_size)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    final = estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters=200)
    metrics = {
        "tokenizer": tokenizer_kind,
        "vocab_size": tokenizer.vocab_size,
        "tokens": len(data),
        "params": model.num_parameters(),
        "val_loss": round(final["val"], 4),
        "val_perplexity": round(math.exp(final["val"]), 2),
    }
    if verbose:
        print(f"final: val loss {final['val']:.4f}  val perplexity {metrics['val_perplexity']}")

    if save:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        path = CHECKPOINT_DIR / f"{out_name}.pt"
        torch.save(
            {"model_state": model.state_dict(), "config": config.__dict__, "tokenizer": tokenizer.config},
            path,
        )
        (CHECKPOINT_DIR / f"{out_name}_history.json").write_text(json.dumps(history, indent=2))
        if verbose:
            print(f"saved -> {path}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the transformer.")
    parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-position", action="store_true")
    parser.add_argument("--name", default="model")
    args = parser.parse_args()
    train(
        tokenizer_kind=args.tokenizer, vocab_size=args.vocab_size, iters=args.iters,
        block_size=args.block_size, batch_size=args.batch_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, lr=args.lr,
        use_position=not args.no_position, out_name=args.name,
    )


if __name__ == "__main__":
    main()
