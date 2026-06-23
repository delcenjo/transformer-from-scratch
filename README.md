# Character-level Transformer (from scratch)

![CI](https://github.com/delcenjo/char-transformer/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

A small GPT-style language model built from scratch in PyTorch. The transformer
internals (multi-head self-attention, causal masking, residual blocks and
positional embeddings) are written by hand with basic tensor operations rather
than `torch.nn.Transformer`, so the mechanics are visible and testable.

It works at the character level: the vocabulary is just the set of distinct
characters in the text, and the model is trained to predict the next character.
The default corpus is the tiny Shakespeare dataset.

## How the model works

1. Each character index is turned into a vector by a token embedding, and its
   position is added through a separate position embedding.
2. The sequence passes through several transformer blocks. Each block applies, with
   a residual connection and pre-layer-normalisation, a self-attention layer and a
   small feed-forward network.
3. Attention is computed directly: one linear layer produces the query, key and
   value projections, which are reshaped into heads. The scaled dot-product scores
   are masked so a position cannot attend to later positions (this lower-triangular
   mask is what makes the model autoregressive), turned into weights with a softmax,
   and used to take a weighted sum of the values.
4. A final layer norm and a linear head produce a score for every character in the
   vocabulary. Training minimises the cross-entropy between those scores and the
   actual next character.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

python scripts/download_data.py        # download tiny Shakespeare
python -m chartransformer.train        # train and save a checkpoint
python -m chartransformer.generate     # sample text from the checkpoint
pytest
```

## Results

A small model (818K parameters: 4 layers, 4 heads, embedding size 128, context
length 64) trained for 2000 steps on CPU. Cross-entropy loss over training:

| step | train | val  |
| ---- | ----- | ---- |
| 0    | 4.41  | 4.40 |
| 600  | 2.26  | 2.26 |
| 1200 | 2.02  | 2.05 |
| 2000 | 1.82  | 1.93 |

The loss falls from 4.41 (roughly random over 65 characters) to about 1.9. A sample
generated after training:

```
LEORTES:
Capperins, butck the gire his fapor him.

DUCESTISTH:
Ling is the for life in we on and ming,
Where may as and the parnsts.

NOLENGES:
I when that haps by cherks hearth her buth dight?
```

The text is not real English, which is expected at this size and training budget,
but the model clearly picks up the structure of the plays: capitalised speaker
names followed by a colon, line breaks, and common short words. Training for longer
with a larger context and embedding size produces more coherent output.

## Tests

The unit tests check the forward-pass shapes, that attention is genuinely causal
(changing a later token does not change the logits at earlier positions), and the
encode/decode round-trip of the character dataset.

## Possible next steps

- A larger model and a longer context window.
- Byte-pair tokenisation instead of single characters.
- Learning-rate warmup and cosine decay.
