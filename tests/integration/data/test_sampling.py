"""Behavioral coverage tests for epoch sampling and random compatibility."""

import numpy as np
import pytest
import torch

from decoderlab.config import (
    GPTConfig,
)
from decoderlab.data.datasets import TextDataset
from decoderlab.data.sampling import EpochDataset
from decoderlab.evaluation.validation import estimate_loss
from decoderlab.model import DecoderLab


def shards():
    # Includes shards too short individually for a sequence.
    return [np.arange(3), np.arange(3, 11), np.arange(11, 20)]


def test_sequential_coverage_includes_shard_boundaries_and_tail(monkeypatch):
    original_read = EpochDataset._read
    original_search = np.searchsorted

    def bounded_read(self, start, length):
        # A nonempty read must make progress: at most one shard lookup per token.
        remaining = length

        def search(*args, **kwargs):
            nonlocal remaining
            assert remaining > 0, "Shard read did not consume the requested tokens"
            remaining -= 1
            return original_search(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(np, "searchsorted", search)
            return original_read(self, start, length)

    monkeypatch.setattr(EpochDataset, "_read", bounded_read)
    ds = EpochDataset(shards(), 4, shuffle=False)
    x, y = ds.get_batch_on_cpu(len(ds))
    assert x[:, 0].tolist() == [0, 4, 8, 12, 15]
    assert torch.equal(y, x + 1)
    assert set(x.flatten().tolist()) == set(range(19))
    assert set(y.flatten().tolist()) == set(range(1, 20))
    assert ds.epoch == 1 and ds.position == 0
    for invalid in ([], [np.arange(4)]):
        with pytest.raises(ValueError):
            EpochDataset(invalid, 4)
    for invalid in (0, -1):
        with pytest.raises(ValueError):
            EpochDataset(shards(), invalid)
    small = EpochDataset([np.arange(3)], 1, shuffle=False)
    assert small.get_batch_on_cpu(2)[0].tolist() == [[0], [1]]
    tail = EpochDataset([np.arange(10)], 4, shuffle=False)
    assert len(tail) == 3
    assert tail.get_batch_on_cpu(3)[0][:, 0].tolist() == [0, 4, 5]


def test_partial_batch_wraps_without_dropping_sequences():
    ds = EpochDataset(shards(), 4, shuffle=False)
    x, _ = ds.get_batch_on_cpu(7)
    assert x[:, 0].tolist() == [0, 4, 8, 12, 15, 0, 4]
    assert ds.epoch == 1 and ds.position == 2
    ds.get_batch_on_cpu(9)
    assert ds.epoch == 3 and ds.position == 1


def test_shuffle_covers_each_sequence_and_is_reproducible():
    ds = EpochDataset([np.arange(81)], 4, seed=19)
    other = EpochDataset([np.arange(81)], 4, seed=19)
    first = ds.get_batch_on_cpu(20)[0][:, 0].tolist()
    assert sorted(first) == list(range(0, 80, 4))
    assert first == other.get_batch_on_cpu(20)[0][:, 0].tolist()
    assert first != ds.get_batch_on_cpu(20)[0][:, 0].tolist()
    expected_order = torch.randperm(20, generator=torch.Generator().manual_seed(21))
    assert ds.get_batch_on_cpu(20)[0][:, 0].tolist() == (expected_order * 4).tolist()


def test_sampler_does_not_advance_global_rng():
    rng = torch.get_rng_state().clone()
    ds = EpochDataset(shards(), 4)
    ds.get_batch_on_cpu(13)
    assert torch.equal(rng, torch.get_rng_state())


def test_resume_matches_next_batches_across_epochs():
    ds = EpochDataset(shards(), 4, seed=9)
    ds.get_batch_on_cpu(3)
    state = ds.state_dict()
    assert state["version"] == 1
    restored = EpochDataset(shards(), 4, seed=9)
    restored.load_state_dict(state)
    for _ in range(4):
        expected = ds.get_batch_on_cpu(3)
        actual = restored.get_batch_on_cpu(3)
        assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    assert ds.state_dict() == restored.state_dict()


def test_distributed_ranks_partition_one_global_stream_and_resume():
    full = EpochDataset([np.arange(81)], 4, seed=9)
    ranks = [
        EpochDataset([np.arange(81)], 4, seed=9, rank=r, world_size=2) for r in range(2)
    ]
    for _ in range(4):
        expected, _ = full.get_batch_on_cpu(6)
        pieces = [ds.get_batch_on_cpu(3)[0] for ds in ranks]
        assert torch.equal(expected, torch.cat(pieces))
        assert ranks[0].state_dict() == ranks[1].state_dict()
    restored = EpochDataset([np.arange(81)], 4, seed=9, rank=1, world_size=2)
    restored.load_state_dict(ranks[0].state_dict())
    assert torch.equal(restored.get_batch_on_cpu(3)[0], ranks[1].get_batch_on_cpu(3)[0])


@pytest.mark.parametrize("change", [{"world_size": 2}, {"seed": 8}, {"shuffle": False}])
def test_resume_rejects_incompatible_sampler(change):
    ds = EpochDataset(shards(), 4)
    other = EpochDataset(shards(), 4, **change)
    with pytest.raises(ValueError, match="mismatch"):
        other.load_state_dict(ds.state_dict())
    before = ds.state_dict()
    for epoch, position in [(-1, 0), (0, -1), (0, len(ds))]:
        with pytest.raises(ValueError):
            ds.load_state_dict({**before, "epoch": epoch, "position": position})
        assert ds.state_dict() == before
    for position in (0, len(ds) - 1):
        ds.load_state_dict({**before, "epoch": 2, "position": position})
        assert ds.epoch == 2 and ds.position == position


def test_evaluation_is_repeatable_and_does_not_consume_training_data():
    train = EpochDataset([np.arange(81) % 16], 4)
    val = EpochDataset([np.arange(41) % 16], 4, shuffle=False)
    train.get_batch_on_cpu(3)
    state = train.state_dict()
    model = DecoderLab(
        GPTConfig(vocab_size=16, block_size=4, n_embd=8, n_head=2, n_layer=1)
    )
    first = estimate_loss(model, train, val, 2, 2, "cpu")
    assert estimate_loss(model, train, val, 2, 2, "cpu") == first
    assert train.state_dict() == state
    assert val.position == 0
    assert model.training


def test_random_mode_retains_random_windows(monkeypatch):
    ds = TextDataset([np.arange(20)], 4)
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor([2, 2]))
    x, y = ds.get_batch_on_cpu(2)
    assert x[:, 0].tolist() == [2, 2]
    assert torch.equal(y, x + 1)


@pytest.mark.parametrize("dataset_type", [TextDataset, EpochDataset])
def test_dataset_declares_distributed_metadata_at_construction(dataset_type):
    default = dataset_type([np.arange(41)], 4)
    assert default.rank == 0 and default.world_size == 1
    dataset = dataset_type([np.arange(41)], 4, rank=1, world_size=2)
    assert dataset.rank == 1
    assert dataset.world_size == 2
    if dataset_type is TextDataset:
        assert (
            dataset.state_dict() is None
        )  # Legacy random sampling has no private RNG.
        dataset.batch_generator = torch.Generator().manual_seed(73)
        state = dataset.state_dict()
        assert state is not None
        restored = TextDataset([np.arange(41)], 4, rank=1, world_size=2)
        restored.load_state_dict(state)
        expected = dataset.get_batch_on_cpu(3)
        actual = restored.get_batch_on_cpu(3)
        assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
        advanced, resumed = dataset.state_dict(), restored.state_dict()
        assert advanced is not None and resumed is not None
        assert torch.equal(advanced["rng_state"], resumed["rng_state"])
        previous_rng = resumed["rng_state"].clone()
        for key, changed in (
            ("kind", "epoch"),
            ("version", 2),
            ("shard_lengths", [99]),
            ("block_size", 8),
            ("world_size", 1),
        ):
            with pytest.raises(ValueError, match=key):
                restored.load_state_dict({**state, key: changed})
            rejected = restored.state_dict()
            assert rejected is not None
            assert torch.equal(rejected["rng_state"], previous_rng)


@pytest.mark.parametrize("rank,world_size", [(0, 0), (-1, 2), (2, 2)])
def test_random_dataset_rejects_invalid_distributed_metadata(rank, world_size):
    for cls in (TextDataset, EpochDataset):
        with pytest.raises(ValueError, match="rank/world_size"):
            cls([np.arange(41)], 4, rank=rank, world_size=world_size)


@pytest.mark.parametrize("strategy", ["epoch", "random"])
@pytest.mark.parametrize("distributed", [None, (1, 2)])
def test_dataset_factory_preserves_identity_and_sampling_policy(
    tmp_path, monkeypatch, strategy, distributed
):
    """The dataset factory has contracts beyond the standalone sampler tests."""
    from decoderlab.config import SamplingConfig, TrainConfig
    from decoderlab.data import loading
    from decoderlab.runtime.distributed import DistributedContext
    from decoderlab.tokenizer import CharTokenizer
    from decoderlab.tokenizer.identity import tokenizer_sha256

    tokenizer = CharTokenizer(list("abcd"))
    expected_fingerprint = tokenizer_sha256(tokenizer)
    context = DistributedContext(True, 1, 1, 2) if distributed else None
    config = TrainConfig(
        tokens_path=str(tmp_path),
        seed=73,
        preload=True,
        preload_workers=2,
        prefetch_batches=1,
        sampling=SamplingConfig(strategy=strategy, shuffle=False, seed=19),
    )
    calls = []

    def load(
        path,
        *,
        identity_out,
        expected_tokenizer_sha256,
        expected_vocab_size,
        preload,
        preload_workers,
    ):
        assert expected_tokenizer_sha256 == expected_fingerprint
        assert expected_vocab_size == 4
        assert preload is True and preload_workers == 2
        assert identity_out == {}
        identity_out.update(split=path.name)
        calls.append(path.name)
        return [np.arange(41) % 4]

    monkeypatch.setattr(loading, "load_token_shards", load)
    train, val = loading.build_datasets(config, 4, 4, context, tokenizer=tokenizer)
    assert calls == ["train", "validation"]
    assert train.identity == {"split": "train"}
    assert val.identity == {"split": "validation"}
    assert (train.rank, train.world_size) == (distributed or (0, 1))
    assert (val.rank, val.world_size) == (distributed or (0, 1))
    assert isinstance(val, EpochDataset) and val.shuffle is False
    if strategy == "epoch":
        assert isinstance(train, EpochDataset)
        assert train.shuffle is False and train.seed == 19
    else:
        assert train.batch_generator is not None
        assert train.batch_generator.initial_seed() == 19
    expected_fingerprint = None
    loading.build_datasets(config, 4, 4, context)
