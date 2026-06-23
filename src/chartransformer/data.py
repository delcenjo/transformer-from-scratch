"""Dataset helpers: turn text into a tensor of token ids and sample batches."""

from __future__ import annotations

from pathlib import Path

import torch


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def encode_text(text: str, tokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def split(data: torch.Tensor, train_fraction: float = 0.9):
    cut = int(train_fraction * len(data))
    return data[:cut], data[cut:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str = "cpu"):
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in starts])
    return x.to(device), y.to(device)
