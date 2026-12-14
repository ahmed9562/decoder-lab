import tempfile
from pathlib import Path

import pytest

from decoderlab.tokenizer import CharTokenizer


def test_roundtrip():
    tok = CharTokenizer.from_text("hello world")
    s = "hello world"
    assert tok.decode(tok.encode(s)) == s


def test_save_and_load_roundtrip():
    tok = CharTokenizer.from_text("the quick brown fox")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "tokenizer.json")
        tok.save(path)
        loaded = CharTokenizer.load(path)
        assert loaded.vocab_size == tok.vocab_size
        assert loaded.encode("fox") == tok.encode("fox")


def test_vocab_size_matches_unique_chars():
    tok = CharTokenizer.from_text("aabbcc")
    assert tok.vocab_size == 3


def test_empty_string():
    tok = CharTokenizer.from_text("abc")
    assert tok.encode("") == []
    assert tok.decode([]) == ""


def test_vocabulary_is_deterministic():
    tok = CharTokenizer.from_text("cbacba")
    assert tok.chars == ["a", "b", "c"]


def test_unknown_character_raises():
    tok = CharTokenizer.from_text("abc")

    with pytest.raises(KeyError):
        tok.encode("d")
