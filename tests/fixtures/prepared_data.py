"""Shared real tokenizer and prepared-shard fixture for CPU workflows."""

import json

import pytest

from decoderlab.api import FastBPETokenizer, prepare_data, train_tokenizer


@pytest.fixture
def prepared(tmp_path):
    source = tmp_path / "corpus.jsonl"
    text = "Once upon a time a robot read a story about the sun and the moon."
    source.write_text(
        "\n".join(json.dumps({"text": text}) for _ in range(20)), encoding="utf-8"
    )
    tokenizer_path = tmp_path / "tokenizers" / "bpe.json"
    train_tokenizer(tokenizer_path, 96, "sample-10BT", None, None, source)
    tokenizer = FastBPETokenizer.load(tokenizer_path)
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.encode_batch([text, text]) == [tokenizer.encode(text)] * 2
    data = tmp_path / "prepared"
    prepare_data(
        tokenizer_path,
        data,
        input_path=source,
        validation_every=4,
        batch_size=3,
        target_tokens_per_shard=128,
    )
    for split, count in (("train", 15), ("validation", 5)):
        manifest = json.loads((data / split / "manifest.json").read_text())
        assert manifest["num_documents"] == count
        assert manifest["vocab_size"] == tokenizer.vocab_size
        assert manifest["num_tokens"] > 16
        assert manifest["num_shards"] == len(list((data / split).glob("*.bin")))
    return tokenizer_path, tokenizer, data
