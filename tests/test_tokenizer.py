from chartransformer.tokenizer import (
    BPETokenizer,
    CharTokenizer,
    tokenizer_from_config,
)


def test_char_roundtrip():
    tokenizer = CharTokenizer.train("hello world")
    assert tokenizer.decode(tokenizer.encode("hello")) == "hello"


def test_char_vocab_size():
    tokenizer = CharTokenizer.train("aabbc")
    assert tokenizer.vocab_size == 3


def test_bpe_roundtrip():
    text = "the cat sat on the mat. the cat ran fast."
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bpe_reduces_token_count():
    text = "abab abab abab abab abab"
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    assert len(tokenizer.encode(text)) < len(text.encode("utf-8"))


def test_bpe_handles_unicode():
    tokenizer = BPETokenizer.train("cafe resume naive", vocab_size=300)
    assert tokenizer.decode(tokenizer.encode("cafe")) == "cafe"


def test_config_roundtrip():
    for tokenizer in (CharTokenizer.train("hello"), BPETokenizer.train("hello world hello", vocab_size=300)):
        restored = tokenizer_from_config(tokenizer.config)
        assert restored.encode("hello") == tokenizer.encode("hello")
