import json

import numpy as np
import pytest
import torch

from decoderlab.data.datasets import TextDataset, load_token_shards, train_val_split
from decoderlab.data.preparation.shards import TokenShardWriter
from tests.helpers import non_utf8_default_reads


def test_token_shard_writer_counts_written_shards(tmp_path):
    out_dir = tmp_path / "shards"
    writer = TokenShardWriter(
        output_dir=out_dir,
        target_tokens_per_shard=5,
        prefix="train",
        dtype="uint16",
    )

    writer.add_document([1, 2, 3])
    assert writer.num_shards == 0

    writer.add_document([4, 5, 6])
    assert writer.num_shards == 1

    writer.add_document([7, 8, 9])
    writer.close()

    assert writer.num_shards == 3
    assert sorted(p.name for p in out_dir.glob("*.bin")) == [
        "train_00000.bin",
        "train_00001.bin",
        "train_00002.bin",
    ]


def test_token_shard_writer_returns_zero_for_empty_output(tmp_path):
    out_dir = tmp_path / "empty_shards"
    writer = TokenShardWriter(
        output_dir=out_dir,
        target_tokens_per_shard=10,
        prefix="train",
        dtype="uint16",
    )

    assert writer.num_shards == 0
    writer.close()
    assert writer.num_shards == 0


def test_load_token_shards_validates_manifest(tmp_path, monkeypatch):
    out_dir = tmp_path / "train"
    writer = TokenShardWriter(
        output_dir=out_dir,
        target_tokens_per_shard=10,
        prefix="train",
        dtype="uint16",
    )
    writer.add_document([1, 2, 3, 4])
    writer.close()

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dtype": "uint16",
                "vocab_size": 8,
                "num_tokens": 4,
                "num_shards": 1,
                "description": "Ё training shards",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with non_utf8_default_reads(monkeypatch, out_dir / "manifest.json"):
        shards = load_token_shards(
            out_dir,
            expected_vocab_size=8,
        )
    assert len(shards) == 1
    assert shards[0].tolist() == [1, 2, 3, 4]

    with pytest.raises(ValueError, match="vocabulary mismatch"):
        load_token_shards(
            out_dir,
            expected_vocab_size=9,
        )


def test_load_token_shards_rejects_stale_files_against_manifest(tmp_path):
    out_dir = tmp_path / "train"
    writer = TokenShardWriter(
        output_dir=out_dir,
        target_tokens_per_shard=10,
        prefix="train",
        dtype="uint16",
    )
    writer.add_document([1, 2])
    writer.close()
    (out_dir / "train_stale.bin").write_bytes(
        np.asarray([3, 4], dtype=np.uint16).tobytes()
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dtype": "uint16",
                "vocab_size": 8,
                "num_tokens": 2,
                "num_shards": 1,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Shard count mismatch"):
        load_token_shards(out_dir)


def test_train_val_split_sizes():
    data = torch.arange(1000)
    train, val = train_val_split(data, val_fraction=0.1)
    assert len(train) + len(val) == 1000
    assert len(val) == 100
    assert torch.equal(torch.cat((train, val)), data)
    assert train[-1].item() == 899 and val[0].item() == 900


def test_get_batch_contains_shifted_targets(tmp_path):
    path = tmp_path / "data.bin"

    np.arange(100, dtype=np.int64).tofile(path)

    data = np.memmap(path, dtype=np.int64, mode="r", shape=(100,))
    ds = TextDataset([data], block_size=8)

    x, y = ds.get_batch(batch_size=4, device="cpu")
    assert torch.equal(y, x + 1)

    x_cpu, y_cpu = ds.get_batch_on_cpu(batch_size=4)
    assert x_cpu.device.type == "cpu"
    assert y_cpu.device.type == "cpu"
    assert torch.equal(y_cpu, x_cpu + 1)
    # Real metadata-only transfer verifies both placement paths without CUDA.
    x_meta, y_meta = ds.get_batch(batch_size=4, device="meta")
    assert x_meta.device.type == y_meta.device.type == "meta"
    assert x_meta.shape == y_meta.shape == (4, 8)
    with pytest.raises(ValueError):
        ds.get_batch_on_cpu(0)
    singleton = TextDataset([np.array([4, 5])], block_size=1)
    x_one, y_one = singleton.get_batch_on_cpu(1)
    assert x_one.tolist() == [[4]] and y_one.tolist() == [[5]]
    for invalid in (0, -1):
        with pytest.raises(ValueError):
            TextDataset([np.arange(5)], block_size=invalid)


def test_dataset_rejects_data_shorter_than_block_size(tmp_path):
    path = tmp_path / "data.bin"

    np.arange(4, dtype=np.int64).tofile(path)

    data = np.memmap(path, dtype=np.int64, mode="r", shape=(4))
    with pytest.raises(ValueError):
        TextDataset([data], block_size=8)


def test_dataset_rejects_data_equal_to_block_size(tmp_path):
    path = tmp_path / "data.bin"

    np.arange(8, dtype=np.int64).tofile(path)

    data = np.memmap(path, dtype=np.int64, mode="r", shape=(8))

    with pytest.raises(ValueError):
        TextDataset([data], block_size=8)
