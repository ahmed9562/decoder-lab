"""Malformed corpus/shard inputs must fail before training sees their bytes."""

import json

import numpy as np
import pytest

from decoderlab.data.datasets import load_token_memmap, load_token_shards
from decoderlab.data.preparation.shards import TokenShardWriter
from tests.helpers import non_utf8_default_reads


@pytest.mark.parametrize(
    "metadata,match",
    [
        ({"num_tokens": 4}, "dtype"),
        ({"dtype": "uint16"}, "num_tokens"),
        ({"dtype": "not-a-dtype", "num_tokens": 4}, "dtype"),
        ({"dtype": "uint16", "num_tokens": "4"}, "num_tokens"),
        ({"dtype": "uint16", "num_tokens": -1}, ">= 0"),
        ({"dtype": "uint16", "num_tokens": 3}, "size mismatch"),
    ],
)
def test_memmap_rejects_inconsistent_metadata(tmp_path, metadata, match):
    path = tmp_path / "tokens.bin"
    np.arange(4, dtype="uint16").tofile(path)
    metadata_path = path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=match):
        load_token_memmap(path)


@pytest.mark.parametrize("dtype", ["uint16", "uint32"])
def test_memmap_reads_values_in_the_declared_binary_format(
    tmp_path, dtype, monkeypatch
):
    path = tmp_path / "tokens.bin"
    values = [1, 257, 65535] if dtype == "uint16" else [1, 65537, 1000000]
    np.array(values, dtype=dtype).tofile(path)
    metadata = path.with_suffix(".json")
    metadata.write_text(
        json.dumps(
            {"dtype": dtype, "num_tokens": len(values), "description": "Ё corpus"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with non_utf8_default_reads(monkeypatch, metadata):
        for encoding in (None, "locale"):
            with pytest.raises(UnicodeDecodeError):
                metadata.read_text(encoding=encoding)
        assert "Ё corpus" in metadata.read_text(encoding="utf-8")
        loaded = load_token_memmap(path)
    assert loaded.dtype == np.dtype(dtype)
    assert loaded.tolist() == values
    assert not loaded.flags.writeable


@pytest.mark.parametrize("preload", [False, True])
def test_misaligned_shard_is_rejected_before_mapping_or_preloading(tmp_path, preload):
    (tmp_path / "bad.bin").write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="aligned"):
        load_token_shards(tmp_path, preload=preload)


def test_empty_and_invalid_manifest_fail_explicitly(tmp_path):
    with pytest.raises(FileNotFoundError, match="Token corpus not found"):
        load_token_memmap(tmp_path / "missing.bin")
    with pytest.raises(FileNotFoundError, match="Token shard directory not found"):
        load_token_shards(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="No token shards found"):
        load_token_shards(tmp_path)
    (tmp_path / "empty.bin").write_bytes(b"")
    with pytest.raises(NotADirectoryError, match="Expected token shard directory"):
        load_token_shards(tmp_path / "empty.bin")
    with pytest.raises(FileNotFoundError, match="Token corpus metadata not found"):
        load_token_memmap(tmp_path / "empty.bin")
    with pytest.raises(ValueError, match="empty"):
        load_token_shards(tmp_path)
    (tmp_path / "manifest.json").write_text("[]")
    with pytest.raises(ValueError, match="manifest"):
        load_token_shards(tmp_path)
    (tmp_path / "manifest.json").unlink()
    np.array([4, 5], dtype="uint16").tofile(tmp_path / "later.bin")
    assert [shard.tolist() for shard in load_token_shards(tmp_path)] == [[4, 5]]


def test_declared_token_count_and_dtype_are_verified(tmp_path):
    np.arange(4, dtype="uint16").tofile(tmp_path / "data.bin")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"dtype": "uint16", "num_tokens": 8}))
    with pytest.raises(ValueError, match="Token count mismatch"):
        load_token_shards(tmp_path)
    manifest.write_text(json.dumps({"dtype": "uint32", "num_tokens": 4}))
    with pytest.raises(ValueError, match="does not match"):
        load_token_shards(tmp_path, dtype="uint16")
    for dtype in ("uint16", "uint32"):
        np.arange(4, dtype=dtype).tofile(tmp_path / "data.bin")
        manifest.write_text(json.dumps({"dtype": dtype, "num_tokens": 4}))
        assert load_token_shards(tmp_path, dtype=dtype)[0].tolist() == [0, 1, 2, 3]
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="Unsupported"):
        load_token_shards(tmp_path, dtype="float32")


@pytest.mark.parametrize(
    "tokens,error", [([-1], ValueError), ([65536], ValueError), ([1.5], TypeError)]
)
def test_shard_writer_rejects_lossy_or_out_of_range_ids(tmp_path, tokens, error):
    writer = TokenShardWriter(tmp_path, 10, "train", "uint16")
    with pytest.raises(error):
        writer.add_document(tokens)
    writer.close()
    assert not list(tmp_path.glob("*.bin"))
    assert writer.num_tokens == 0


def test_document_boundaries_survive_shard_rollover(tmp_path):
    writer = TokenShardWriter(tmp_path, 5, "train", "uint16")
    writer.add_document([1, 2, 3, 4, 5, 6])  # One oversized document remains intact.
    writer.add_document([7, 8])
    writer.close()
    shards = [
        np.fromfile(p, dtype="uint16").tolist() for p in sorted(tmp_path.glob("*.bin"))
    ]
    assert shards == [[1, 2, 3, 4, 5, 6], [7, 8]]
    assert writer.num_tokens == 8
    assert writer.num_documents == 2


def test_preparation_preserves_document_order_eos_and_global_split_across_batches(
    tmp_path,
):
    from decoderlab.data.preparation.pipeline import prepare_data
    from decoderlab.tokenizer import FastBPETokenizer

    texts = ["alpha", "beta", "gamma", "delta"]
    tokenizer = FastBPETokenizer.from_iterator(texts, vocab_size=64)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    source = tmp_path / "corpus.txt"
    source.write_text("\n".join(texts), encoding="utf-8")
    output = tmp_path / "prepared"
    prepare_data(
        tokenizer_path,
        output,
        input_path=source,
        validation_every=2,
        batch_size=3,
        target_tokens_per_shard=4,
    )
    for split, selected in [("train", texts[::2]), ("validation", texts[1::2])]:
        expected = []
        for text in selected:
            expected.extend(tokenizer.encode(text))
            expected.append(tokenizer.eos_token_id)
        actual = np.concatenate(
            [
                np.fromfile(path, dtype="uint16")
                for path in sorted((output / split).glob("*.bin"))
            ]
        )
        assert actual.tolist() == expected
        manifest = json.loads((output / split / "manifest.json").read_text())
        assert manifest["num_documents"] == 2
        assert manifest["num_tokens"] == len(expected)


@pytest.mark.parametrize("kind", ["char", "bpe"])
def test_same_size_tokenizer_or_shard_replacement_is_rejected(tmp_path, kind):
    from decoderlab.checkpoints.io import sha256_file
    from decoderlab.tokenizer import CharTokenizer
    from decoderlab.tokenizer.identity import tokenizer_sha256

    if kind == "char":
        tokenizer = CharTokenizer(list("abcd"))
        other = CharTokenizer(list("bacd"))
    else:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE

        from decoderlab.tokenizer import FastBPETokenizer

        tokenizer = FastBPETokenizer(
            Tokenizer(
                BPE(
                    vocab={"<unk>": 0, "a": 1, "b": 2, "c": 3},
                    merges=[],
                    unk_token="<unk>",
                )
            )
        )
        other = FastBPETokenizer(
            Tokenizer(
                BPE(
                    vocab={"<unk>": 0, "a": 2, "b": 1, "c": 3},
                    merges=[],
                    unk_token="<unk>",
                )
            )
        )
    assert tokenizer.vocab_size == other.vocab_size
    assert tokenizer.encode("ab") != other.encode("ab")
    assert tokenizer_sha256(tokenizer) != tokenizer_sha256(other)
    import hashlib

    payload = (
        {"type": "char", "chars": tokenizer.chars}
        if isinstance(tokenizer, CharTokenizer)
        else json.loads(tokenizer._tokenizer.to_str())
    )
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    assert tokenizer_sha256(tokenizer) == hashlib.sha256(canonical).hexdigest()
    unicode_tokenizer = CharTokenizer(list("éab"))
    expected_unicode = '{"chars":["é","a","b"],"type":"char"}'.encode()
    assert (
        tokenizer_sha256(unicode_tokenizer)
        == hashlib.sha256(expected_unicode).hexdigest()
    )
    shard = tmp_path / "train_00000.bin"
    np.array([0, 1, 2, 3] * 8, dtype="uint16").tofile(shard)
    manifest = {
        "dtype": "uint16",
        "vocab_size": 4,
        "num_tokens": 32,
        "num_shards": 1,
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "shards": [
            {
                "name": shard.name,
                "bytes": shard.stat().st_size,
                "sha256": sha256_file(shard),
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    identity = {}
    load_token_shards(tmp_path, identity_out=identity)
    assert identity == {"dtype": "uint16", "shards": manifest["shards"]}
    assert (
        len(
            load_token_shards(
                tmp_path, expected_tokenizer_sha256=tokenizer_sha256(tokenizer)
            )
        )
        == 1
    )
    with pytest.raises(ValueError, match="tokenizer identity"):
        load_token_shards(tmp_path, expected_tokenizer_sha256=tokenizer_sha256(other))
    renamed = dict(manifest, shards=[dict(manifest["shards"][0], name="other.bin")])
    (tmp_path / "manifest.json").write_text(json.dumps(renamed))
    with pytest.raises(ValueError, match="identity/name"):
        load_token_shards(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    np.array([3, 2, 1, 0] * 8, dtype="uint16").tofile(shard)
    with pytest.raises(ValueError, match="content identity"):
        load_token_shards(tmp_path)
    # Missing historical identities warn, but must not prevent legacy loading.
    (tmp_path / "manifest.json").write_text(json.dumps({"dtype": "uint16"}))
    with pytest.warns(RuntimeWarning, match="Legacy dataset lacks tokenizer identity"):
        loaded = load_token_shards(
            tmp_path, expected_tokenizer_sha256=tokenizer_sha256(tokenizer)
        )
    assert loaded[0].tolist() == [3, 2, 1, 0] * 8
    (tmp_path / "manifest.json").unlink()
    with pytest.warns(RuntimeWarning, match="Legacy dataset"):
        assert (
            load_token_shards(tmp_path, expected_tokenizer_sha256="expected")[
                0
            ].tolist()
            == loaded[0].tolist()
        )


def test_explicit_data_export_is_atomic_and_refuses_overwrite(tmp_path, monkeypatch):
    import decoderlab.data.preparation.hellaswag as module

    monkeypatch.setattr(
        module,
        "load_validation",
        lambda: iter([{"label": i, "text": "café"} for i in range(3)]),
    )
    output = tmp_path / "validation.jsonl"
    assert module.prepare_hellaswag(output, 2) == 2
    assert [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ] == [{"label": i, "text": "café"} for i in range(2)]
    with pytest.raises(FileExistsError):
        module.prepare_hellaswag(output)
    broken = tmp_path / "broken.jsonl"
    monkeypatch.setattr(module, "load_validation", lambda: iter([]))
    with pytest.raises(ValueError, match="no examples"):
        module.prepare_hellaswag(broken)
    assert not broken.exists()
    assert not list(tmp_path.glob("*.tmp"))

    def interrupted():
        yield {"label": 0}
        raise OSError("source disconnected")

    monkeypatch.setattr(module, "load_validation", interrupted)
    with pytest.raises(OSError, match="source disconnected"):
        module.prepare_hellaswag(broken)
    assert not broken.exists()
    assert not list(tmp_path.glob("*.tmp"))

    # A destination appearing during export must not be overwritten.
    def racing_source():
        broken.write_text("existing output", encoding="utf-8")
        yield {"label": 0}

    monkeypatch.setattr(module, "load_validation", racing_source)
    with pytest.raises(FileExistsError):
        module.prepare_hellaswag(broken)
    assert broken.read_text() == "existing output"
    assert not list(tmp_path.glob("*.tmp"))
