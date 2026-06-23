"""Character-level dataset utilities.

The vocabulary is simply the set of distinct characters in the text. Each
character maps to an integer, so a string becomes a 1D tensor of indices.
"""

from __future__ import annotations

from pathlib import Path

import torch


class CharDataset:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.data = torch.tensor(self.encode(text), dtype=torch.long)

    @classmethod
    def from_file(cls, path: str | Path) -> "CharDataset":
        return cls(Path(path).read_text(encoding="utf-8"))

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, indices) -> str:
        return "".join(self.itos[int(i)] for i in indices)

    def split(self, train_fraction: float = 0.9):
        cut = int(train_fraction * len(self.data))
        return self.data[:cut], self.data[cut:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str = "cpu"):
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in starts])
    return x.to(device), y.to(device)
