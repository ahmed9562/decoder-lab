import json

import pytest
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE

from decoderlab.tokenizer import load_tokenizer
from decoderlab.tokenizer.fast_bpe import (
    SPECIAL_TOKENS,
    FastBPETokenizer,
)


def test_bpe_training_reserves_chat_and_padding_tokens(tmp_path):
    tokenizer = FastBPETokenizer.from_iterator(
        ["hello there", "assistant response"],
        vocab_size=64,
    )

    ids = tokenizer.special_token_ids
    assert set(ids) == set(SPECIAL_TOKENS)
    assert len(set(ids.values())) == len(SPECIAL_TOKENS)

    for token in SPECIAL_TOKENS.values():
        encoded = tokenizer.encode(token)
        assert len(encoded) == 1
        assert encoded[0] == tokenizer._tokenizer.token_to_id(token)

    assert tokenizer.eos_token_id == ids["eos"]
    assert tokenizer.pad_token_id == ids["pad"]
    assert tokenizer.im_start_token_id == ids["im_start"]
    assert tokenizer.im_sep_token_id == ids["im_sep"]
    assert tokenizer.im_end_token_id == ids["im_end"]
    assert tokenizer.fim_suffix_token_id == ids["fim_suffix"]

    path = tmp_path / "chat-tokenizer.json"
    tokenizer.save(path)
    loaded = FastBPETokenizer.load(path)

    assert loaded.special_token_ids == ids
    assert loaded.encode("<|im_start|>assistant<|im_sep|>") == (
        tokenizer.encode("<|im_start|>assistant<|im_sep|>")
    )
    texts = ["hello there", "assistant response", "café naïve 😀", "tabs\t and\nlines"]
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(texts), encoding="utf-8")
    trained = FastBPETokenizer.from_file(corpus, vocab_size=128)
    assert trained.encode_batch([]) == []
    assert trained.encode_batch(texts) == [trained.encode(text) for text in texts]
    assert [trained.decode(ids) for ids in trained.encode_batch(texts)] == texts
    file_model = tmp_path / "file-tokenizer.json"
    trained.save(file_model)
    reloaded = load_tokenizer(file_model)
    assert isinstance(reloaded, FastBPETokenizer)
    assert reloaded.encode_batch(texts) == trained.encode_batch(texts)
    assert [reloaded.decode(ids) for ids in reloaded.encode_batch(texts)] == texts
    file_model.write_text(json.dumps({"type": "unsupported"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a BPE"):
        FastBPETokenizer.load(file_model)
    with pytest.raises(ValueError, match="Unknown tokenizer type"):
        load_tokenizer(file_model)


def test_bpe_training_requires_room_for_reserved_tokens():
    try:
        FastBPETokenizer.from_iterator(
            ["tiny"],
            vocab_size=len(SPECIAL_TOKENS) - 1,
        )
    except ValueError as exc:
        assert "reserved special tokens" in str(exc)
    else:
        raise AssertionError("Expected too-small vocabulary to be rejected")
    incomplete = FastBPETokenizer(HFTokenizer(BPE()))
    with pytest.raises(ValueError, match="does not contain special token"):
        _ = incomplete.eos_token_id


def test_bpe_minimum_frequency_is_used_and_defaults_preserved():
    texts = ["ababab xyz"] * 10
    default = FastBPETokenizer.from_iterator(texts, 320)
    explicit = FastBPETokenizer.from_iterator(texts, 320, min_frequency=1)
    rare = FastBPETokenizer.from_iterator(texts, 320, min_frequency=1000)
    assert default._tokenizer.to_str() == explicit._tokenizer.to_str()
    assert rare.vocab_size < default.vocab_size
    for value in (0, -1, True):
        with pytest.raises(ValueError, match="min_frequency"):
            FastBPETokenizer.from_iterator(texts, 320, min_frequency=value)
