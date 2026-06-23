"""Run a small ablation study and save the results to checkpoints/ablation.json.

All runs share the same compact configuration and training budget so the numbers
can be compared. The character runs use the same tokenizer, so their perplexities
are directly comparable; the byte-pair run is reported separately because
perplexity is not comparable across different tokenizers.
"""

import json

from chartransformer.train import CHECKPOINT_DIR, train

COMMON = dict(n_embd=128, n_layer=4, block_size=64, batch_size=32, lr=3e-4,
              iters=2000, eval_every=500)

RUNS = [
    ("char baseline", "model", dict(tokenizer_kind="char")),
    ("char, no positional embeddings", "char_nopos", dict(tokenizer_kind="char", use_position=False)),
    ("char, single attention head", "char_1head", dict(tokenizer_kind="char", n_head=1)),
    ("byte-pair (vocab 512)", "bpe", dict(tokenizer_kind="bpe", vocab_size=512)),
]


def main():
    results = []
    for label, out_name, kwargs in RUNS:
        print(f"\n===== {label} =====")
        metrics = train(out_name=out_name, **COMMON, **kwargs)
        results.append({"label": label, **metrics})

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    (CHECKPOINT_DIR / "ablation.json").write_text(json.dumps(results, indent=2))
    print("\n===== summary =====")
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
