"""Tokenizers: a character tokenizer and a byte-pair encoder, both from scratch.

Both expose the same interface (``encode``, ``decode``, ``vocab_size`` and a
``config`` dictionary that can be saved in a checkpoint and reloaded), so the rest
of the code can train on either one and the two can be compared directly.
"""

from __future__ import annotations


def _pair_counts(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge(ids, pair, new_id):
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class CharTokenizer:
    """Maps every distinct character to an integer."""

    def __init__(self, chars):
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.stoi = {ch: i for i, ch in self.itos.items()}

    @classmethod
    def train(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    @property
    def config(self):
        return {"type": "char", "chars": [self.itos[i] for i in range(len(self.itos))]}

    @classmethod
    def from_config(cls, config):
        return cls(config["chars"])


class BPETokenizer:
    """A byte-level byte-pair encoder.

    Training starts from the raw bytes of the text (256 base tokens) and
    repeatedly merges the most frequent adjacent pair into a new token until the
    target vocabulary size is reached.
    """

    def __init__(self, merges=None):
        # merges maps an ordered (a, b) pair to its new token id
        self.merges = dict(merges) if merges else {}
        self.vocab = self._build_vocab()

    def _build_vocab(self):
        vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            vocab[new_id] = vocab[a] + vocab[b]
        return vocab

    @classmethod
    def train(cls, text, vocab_size=512):
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        ids = list(text.encode("utf-8"))
        merges = {}
        for i in range(vocab_size - 256):
            counts = _pair_counts(ids)
            if not counts:
                break
            pair = max(counts, key=counts.get)
            new_id = 256 + i
            ids = _merge(ids, pair, new_id)
            merges[pair] = new_id
        return cls(merges)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            candidates = [(self.merges[pair], pair) for pair in set(zip(ids, ids[1:])) if pair in self.merges]
            if not candidates:
                break
            _, pair = min(candidates)  # smallest new id = earliest learned merge
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        data = b"".join(self.vocab[int(i)] for i in ids)
        return data.decode("utf-8", errors="replace")

    @property
    def config(self):
        return {"type": "bpe", "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()]}

    @classmethod
    def from_config(cls, config):
        merges = {(a, b): new_id for a, b, new_id in config["merges"]}
        return cls(merges)


def build_tokenizer(text, kind="char", vocab_size=512):
    if kind == "char":
        return CharTokenizer.train(text)
    if kind == "bpe":
        return BPETokenizer.train(text, vocab_size=vocab_size)
    raise ValueError(f"Unknown tokenizer kind: {kind}")


def tokenizer_from_config(config):
    if config["type"] == "char":
        return CharTokenizer.from_config(config)
    if config["type"] == "bpe":
        return BPETokenizer.from_config(config)
    raise ValueError(f"Unknown tokenizer type: {config['type']}")
