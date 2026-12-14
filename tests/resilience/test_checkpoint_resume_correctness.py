"""Checkpoint, identity, RNG and generation regressions; final artifacts are never outputs."""

import hashlib
import random
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import ProcessContext, spawn

from decoderlab.checkpoints.io import atomic_write, sha256_file
from decoderlab.checkpoints.loading import load_best_model, load_checkpoint
from decoderlab.checkpoints.saving import save_best_checkpoint, save_checkpoint
from decoderlab.config import GPTConfig, TrainConfig
from decoderlab.model import DecoderLab
from decoderlab.runtime.rng import capture_rng, gather_rng, restore_rank_rng
from decoderlab.tokenizer import CharTokenizer
from decoderlab.training.context import (
    TrainingContext,
    TrainingState,
    parse_resume_state,
    restore_rng_state,
)
from decoderlab.training.factory import build_lr_scheduler
from decoderlab.training.step import apply_optimizer_step


@pytest.fixture
def bundle(tmp_path):
    tokenizer = CharTokenizer(list("abcd"))
    model_config = GPTConfig(vocab_size=4, block_size=4, n_embd=8, n_head=2, n_layer=1)
    config = TrainConfig(device="cpu", train_tokens=16)
    model = DecoderLab(model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = build_lr_scheduler(optimizer, config, 4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    def save(**overrides: Any):
        values: dict[str, Any] = {"optimizer_updates": 1, "skipped_updates": 0}
        values.update(overrides)
        saved_model = values.pop("model", model)
        output = values.pop("out_dir", tmp_path)
        save_checkpoint(
            saved_model,
            tokenizer,
            model_config,
            config,
            optimizer,
            scheduler,
            scaler,
            output,
            1,
            4,
            1.0,
            **values,
        )

    save()
    return SimpleNamespace(
        path=tmp_path,
        tokenizer=tokenizer,
        model_config=model_config,
        config=config,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        save=save,
    )


def test_atomic_failure_preserves_previous_file_and_cleans_temporary(
    tmp_path, monkeypatch
):
    path = tmp_path / "latest.pt"
    path.write_bytes(b"previous complete checkpoint")

    def fail(temporary):
        temporary.write_bytes(b"partial new checkpoint")
        raise OSError("simulated disk failure")

    with pytest.raises(OSError, match="disk failure"):
        atomic_write(path, fail)
    assert path.read_bytes() == b"previous complete checkpoint"
    assert list(tmp_path.iterdir()) == [path]
    import decoderlab.checkpoints.io as checkpoint_io

    def replace_fails(*args):
        raise OSError("replacement denied")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_io.os, "replace", replace_fails)
        with pytest.raises(OSError, match="replacement denied"):
            atomic_write(
                path,
                lambda temporary: temporary.write_bytes(b"complete new checkpoint"),
            )
    assert path.read_bytes() == b"previous complete checkpoint"
    assert list(tmp_path.iterdir()) == [path]
    atomic_write(
        path, lambda temporary: temporary.write_bytes(b"complete new checkpoint")
    )
    assert path.read_bytes() == b"complete new checkpoint"
    assert list(tmp_path.iterdir()) == [path]
    destination = tmp_path / "new" / "nested" / "latest.pt"

    def write_nested(temporary):
        assert temporary.parent == destination.parent
        temporary.write_bytes(b"nested checkpoint")

    syncs = []
    sync = checkpoint_io.os.fsync

    def fsync(fd):
        import stat

        syncs.append(stat.S_ISDIR(checkpoint_io.os.fstat(fd).st_mode))
        sync(fd)

    monkeypatch.setattr(checkpoint_io.os, "fsync", fsync)
    atomic_write(destination, write_nested)
    assert destination.read_bytes() == b"nested checkpoint"
    assert syncs == ([False] if checkpoint_io.os.name == "nt" else [False, True])

    # Exercise the Windows branch on every host without changing process-wide
    # os.name (which would also change pathlib's platform selection).
    from unittest.mock import Mock

    windows_os = SimpleNamespace(
        name="nt",
        close=checkpoint_io.os.close,
        fsync=sync,
        replace=checkpoint_io.os.replace,
        open=Mock(side_effect=AssertionError("Windows must not fsync directories")),
    )
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_io, "os", windows_os)
        atomic_write(destination, lambda temporary: temporary.write_bytes(b"replaced"))
    assert destination.read_bytes() == b"replaced"
    assert not list(destination.parent.glob("*.tmp"))
    windows_os.open.assert_not_called()


def test_checkpoint_hashing_reads_with_an_explicit_bound(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.bin"
    payload = b"checkpoint contents\x00\xff" * 100
    path.write_bytes(payload)
    real_open = Path.open
    reads = []

    class Reader:
        def __enter__(self):
            self.stream = real_open(path, "rb")
            self.eof = False
            return self

        def read(self, size):
            assert not self.eof, "Hashing must terminate when EOF is reached"
            assert isinstance(size, int) and size > 0, (
                "Hashing must not request the entire checkpoint"
            )
            reads.append(size)
            chunk = self.stream.read(size)
            self.eof = chunk == b""
            return chunk

        def __exit__(self, *args):
            self.stream.close()

    def open_file(target, mode="r", *args, **kwargs):
        return (
            Reader()
            if target == path and mode == "rb"
            else real_open(target, mode, *args, **kwargs)
        )

    monkeypatch.setattr(Path, "open", open_file)
    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()
    assert len(reads) >= 2  # Contents and EOF both use bounded reads.


@pytest.mark.parametrize("peer", [False, True])
def test_checkpoint_failure_keeps_original_error_information(peer, monkeypatch):
    from decoderlab.training import checkpoint

    error = OSError("disk is full")
    monkeypatch.setattr(checkpoint.dist, "is_available", lambda: peer)
    monkeypatch.setattr(checkpoint.dist, "is_initialized", lambda: peer)

    def receive(message, src):
        assert src == 0
        message[0] = str(error)

    monkeypatch.setattr(checkpoint.dist, "broadcast_object_list", receive)
    with pytest.raises(RuntimeError, match="disk is full") as caught:
        checkpoint._write_outcome(None if peer else error)
    assert caught.value.__cause__ is (None if peer else error)


def test_committed_checkpoint_uses_immutable_sidecars(bundle):
    import yaml

    from decoderlab.checkpoints.io import snapshot_artifacts

    output = bundle.path / "absent" / "sidecars"
    refs = snapshot_artifacts(
        output, bundle.model_config, bundle.config, bundle.tokenizer, "cpu"
    )
    assert (
        yaml.safe_load((output / refs["config"]["path"]).read_text())["resolved"][
            "device"
        ]
        == "cpu"
    )
    bundle.save(out_dir=bundle.path / "new" / "nested")
    (bundle.path / "config.yaml").write_text("partial root convenience copy")
    (bundle.path / "tokenizer.json").write_text("partial tokenizer convenience copy")
    model, _config, tokenizer, state = load_checkpoint(bundle.path, "cpu")
    assert model == bundle.model_config
    assert tokenizer.encode("abcd") == [0, 1, 2, 3]
    assert state["tokens_seen"] == 4
    assert load_checkpoint(bundle.path)[0] == bundle.model_config
    with pytest.raises(ValueError, match="device"):
        load_checkpoint(bundle.path, "invalid")


def test_best_configuration_is_not_replaced_by_later_latest(bundle):
    import yaml

    nested = bundle.path / "new" / "best"
    save_best_checkpoint(bundle.model, nested, 7, 0.75)
    plain = torch.load(nested / "best.pt", weights_only=True)
    assert plain["step"] == 7 and plain["best_val_loss"] == 0.75
    save_best_checkpoint(
        bundle.model,
        bundle.path,
        1,
        1.0,
        tokenizer=bundle.tokenizer,
        gpt_config=bundle.model_config,
        train_config=bundle.config,
    )
    saved = torch.load(bundle.path / "best.pt", weights_only=True)
    assert saved["format_version"] == 2
    assert saved["step"] == 1 and saved["best_val_loss"] == 1.0
    assert (
        saved["tokenizer_sha256"]
        == hashlib.sha256(b'{"chars":["a","b","c","d"],"type":"char"}').hexdigest()
    )
    assert (
        yaml.safe_load((bundle.path / "config.yaml").read_text())["optimizer"][
            "learning_rate"
        ]
        == 0.0003
    )
    sidecar = bundle.path / saved["artifact_files"]["config"]["path"]
    assert yaml.safe_load(sidecar.read_text())["resolved"]["device"] == "cpu"
    assert load_best_model(bundle.path)[0] == bundle.model_config
    with pytest.raises(ValueError, match="device"):
        load_best_model(bundle.path, "invalid")
    bundle.config.learning_rate = 0.001
    bundle.save()
    assert load_best_model(bundle.path, "cpu")[1].learning_rate == 0.0003
    assert load_checkpoint(bundle.path, "cpu")[1].learning_rate == 0.001

    class Compiled(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._orig_mod = bundle.model
            self.device = bundle.model.device

    wrapped = Compiled()
    bundle.save(model=wrapped)
    assert set(
        torch.load(bundle.path / "latest.pt", weights_only=True)["model"]
    ) == set(bundle.model.state_dict())
    save_best_checkpoint(cast(Any, wrapped), bundle.path, 9, 0.5)
    assert set(torch.load(bundle.path / "best.pt", weights_only=True)["model"]) == set(
        bundle.model.state_dict()
    )


def test_corrupt_sidecar_fails_before_model_construction(bundle, monkeypatch):
    import pickle

    for name, load in [("latest.pt", load_checkpoint), ("best.pt", load_best_model)]:
        bundle.save()
        payload = torch.load(bundle.path / "latest.pt", weights_only=True)
        # Tag real CPU storage as CUDA in this tiny archive. Loading must remap
        # it to CPU without requiring CUDA hardware or constructing a model.
        with monkeypatch.context() as patch:
            patch.setattr(
                torch.serialization,
                "_package_registry",
                list(torch.serialization._package_registry),
            )
            torch.serialization.register_package(
                0,
                lambda storage: "cuda:0" if storage.device.type == "cpu" else None,
                lambda storage, location: None,
            )
            torch.save(payload, bundle.path / name)
        portable = load(bundle.path, "cpu")[3]["model"]
        assert all(tensor.device.type == "cpu" for tensor in portable.values())
        for key, tensor in bundle.model.state_dict().items():
            torch.testing.assert_close(portable[key], tensor, rtol=0, atol=0)
        payload["tokenizer_sha256"] = "0" * 64
        torch.save(payload, bundle.path / name)
        with pytest.raises(ValueError, match="tokenizer identity"):
            load(bundle.path, "cpu")
        payload["unsupported"] = SimpleNamespace(value="not allowlisted")
        # Restore the correct fingerprint so unsafe loading cannot fail for an
        # unrelated identity error instead of the deserialization restriction.
        payload["tokenizer_sha256"] = hashlib.sha256(
            b'{"chars":["a","b","c","d"],"type":"char"}'
        ).hexdigest()
        torch.save(payload, bundle.path / name)
        # A modern torch default must not hide a missing explicit restriction.
        # The environment override only affects loaders that leave it unspecified.
        with monkeypatch.context() as patch:
            patch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)
            patch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            with pytest.raises(pickle.UnpicklingError):
                load(bundle.path, "cpu")
    bundle.save()
    previous = (bundle.path / "latest.pt").read_bytes()
    state = torch.load(bundle.path / "latest.pt", weights_only=True)
    (bundle.path / state["artifact_files"]["tokenizer"]["path"]).write_text("{}")
    with pytest.raises(ValueError, match="identity mismatch"):
        load_checkpoint(bundle.path, "cpu")
    with pytest.raises(ValueError, match="Corrupt content-addressed"):
        bundle.save()
    assert (bundle.path / "latest.pt").read_bytes() == previous
    assert not list((bundle.path / ".artifacts").glob(".staging-*"))


def test_legacy_checkpoint_still_loads_without_new_fields(bundle, monkeypatch):
    # A CUDA-device metadata stand-in plus CPU RNG marker protects direct-save
    # fallback routing without allocating GPU tensors or validating CUDA state.
    from unittest.mock import Mock

    marker = torch.tensor([17, 29], dtype=torch.uint8)
    capture = Mock(return_value=marker)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_rng_state", capture)
        bundle.save(
            model=SimpleNamespace(
                device=torch.device("cuda:1"), state_dict=bundle.model.state_dict
            )
        )
    capture.assert_called_once_with(torch.device("cuda:1"))
    saved = torch.load(bundle.path / "latest.pt", weights_only=True)
    torch.testing.assert_close(saved["rng_state_by_rank"][0]["cuda"], marker)
    bundle.save()
    path = bundle.path / "latest.pt"
    state = torch.load(path, weights_only=True)
    snapshot = capture_rng()
    torch.rand(3)
    bundle.save(
        rng_state_by_rank=[snapshot],
        optimizer_updates=7,
        skipped_updates=2,
        update_accounting_source="tracked",
    )
    written = torch.load(path, weights_only=True)
    import yaml

    sidecar = bundle.path / written["artifact_files"]["config"]["path"]
    assert yaml.safe_load(sidecar.read_text())["resolved"]["device"] == "cpu"
    assert written["format_version"] == 2
    assert (
        written["optimizer_updates"],
        written["skipped_updates"],
        written["update_accounting_source"],
    ) == (7, 2, "tracked")
    assert torch.equal(written["rng_state_by_rank"][0]["torch"], snapshot["torch"])
    assert (
        written["tokenizer_sha256"]
        == hashlib.sha256(b'{"chars":["a","b","c","d"],"type":"char"}').hexdigest()
    )
    bundle.save()
    fallback = torch.load(path, weights_only=True)
    assert fallback["update_accounting_source"] == "unknown"
    assert isinstance(fallback["rng_state_by_rank"], list)
    assert len(fallback["rng_state_by_rank"]) == 1
    assert torch.equal(fallback["rng_state_by_rank"][0]["torch"], torch.get_rng_state())
    state.update(
        rng_state_by_rank=[snapshot],
        optimizer_updates=7,
        skipped_updates=2,
        update_accounting_source="tracked",
        rng_state=snapshot["torch"],
    )
    # CPU byte tensors exercise legacy CUDA-field serialization only; this does
    # not initialize CUDA or claim to verify CUDA RNG restoration.
    state["cuda_rng_state"] = [torch.arange(8, dtype=torch.uint8)]
    torch.save(state, path)
    parsed = parse_resume_state(load_checkpoint(bundle.path, "cpu")[3])
    assert (
        parsed.optimizer_updates,
        parsed.skipped_updates,
        parsed.update_accounting_source,
    ) == (7, 2, "tracked")
    assert parsed.rng_state_by_rank is not None and len(parsed.rng_state_by_rank) == 1
    actual = parsed.rng_state_by_rank[0]
    assert torch.equal(actual["torch"], snapshot["torch"])
    assert actual["python"] == snapshot["python"]
    assert actual["numpy"] == snapshot["numpy"]
    assert actual["cuda"] is None
    assert parsed.rng_state is not None
    assert torch.equal(parsed.rng_state, snapshot["torch"])
    assert parsed.cuda_rng_state is not None
    assert len(parsed.cuda_rng_state) == 1
    assert torch.equal(parsed.cuda_rng_state[0], state["cuda_rng_state"][0])
    for key in (
        "format_version",
        "artifact_files",
        "tokenizer_sha256",
        "rng_state_by_rank",
        "dataset_identity",
        "optimizer_updates",
        "skipped_updates",
        "update_accounting_source",
        "rng_state",
        "cuda_rng_state",
    ):
        state.pop(key, None)
    torch.save(state, path)
    restored = load_checkpoint(bundle.path, "cpu")[3]
    assert restored["tokens_seen"] == 4
    assert restored["optimizer_updates"] is None
    assert restored["rng_state_by_rank"] is None
    legacy = parse_resume_state(restored)
    assert legacy.optimizer_updates is None and legacy.skipped_updates is None
    assert legacy.rng_state_by_rank is None and legacy.rng_state is None
    assert legacy.cuda_rng_state is None
    assert legacy.update_accounting_source == "unknown"
    with pytest.warns(RuntimeWarning, match=r"(?i)rank-specific rng"):
        restore_rng_state(legacy, rank=0, world_size=2, device="cpu")
    state.pop("tokens_seen")
    torch.save(state, path)
    assert load_checkpoint(bundle.path, "cpu")[3]["tokens_seen"] == 0
    legacy.rng_state = snapshot["torch"]
    legacy.cuda_rng_state = [torch.arange(8, dtype=torch.uint8)]
    torch.set_rng_state(snapshot["torch"])
    expected_draws = torch.rand(4)
    import warnings
    from unittest.mock import Mock

    cuda_restore = Mock(side_effect=AssertionError("CPU resume touched CUDA RNG"))
    monkeypatch.setattr(torch.cuda, "set_rng_state", cuda_restore)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        restore_rng_state(legacy, rank=0, world_size=1, device="cpu")
    assert not caught
    cuda_restore.assert_not_called()
    assert torch.equal(torch.rand(4), expected_draws)
    # Device routing only: the setter is a stub and tensors remain on CPU.
    cuda_restore.side_effect = None
    legacy.cuda_rng_state = [
        torch.arange(8, dtype=torch.uint8),
        torch.arange(8, dtype=torch.uint8) + 10,
    ]
    for device, index in (("cuda:0", 0), ("cuda:1", 1), ("cuda", 0)):
        cuda_restore.reset_mock()
        restore_rng_state(legacy, rank=0, world_size=1, device=device)
        cuda_restore.assert_called_once()
        torch.testing.assert_close(
            cuda_restore.call_args.args[0], legacy.cuda_rng_state[index]
        )
        assert cuda_restore.call_args.args[1] == torch.device(device)


def test_rng_restores_python_numpy_torch_independently_for_each_rank(monkeypatch):
    original = capture_rng()
    try:
        snapshots, expected = [], []
        for rank in range(2):
            random.seed(rank + 10)
            np.random.seed(rank + 10)
            torch.manual_seed(rank + 10)
            np.random.normal()  # Populate the cached Gaussian in RandomState.
            snapshots.append(capture_rng())
            assert snapshots[-1]["numpy"] == [
                np.random.get_state()[0],
                np.random.get_state()[1].tolist(),
                *np.random.get_state()[2:],
            ]
            expected.append(
                (
                    random.random(),
                    np.random.random(),
                    torch.rand(3),
                    np.random.normal(size=3),
                )
            )
        assert not torch.equal(expected[0][2], expected[1][2])
        for rank in range(2):
            with pytest.raises(ValueError, match="no rank-local CUDA RNG state"):
                restore_rank_rng(snapshots, rank, 2, device=f"cuda:{rank}")
        # CPU markers and a stubbed setter verify v2 field/device routing only,
        # not actual CUDA state validity or GPU random-sequence continuation.
        from unittest.mock import Mock

        markers = [torch.tensor([rank + 11], dtype=torch.uint8) for rank in range(2)]
        cuda_snapshots = [
            {**snapshot, "cuda": marker}
            for snapshot, marker in zip(snapshots, markers, strict=True)
        ]
        setter = Mock()
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "set_rng_state", setter)
            for rank in range(2):
                setter.reset_mock()
                restore_rank_rng(cuda_snapshots, rank, 2, device=f"cuda:{rank}")
                setter.assert_called_once()
                torch.testing.assert_close(setter.call_args.args[0], markers[rank])
                assert setter.call_args.args[1] == torch.device(f"cuda:{rank}")
                setter.reset_mock()
                restore_rng_state(
                    cast(Any, SimpleNamespace(rng_state_by_rank=cuda_snapshots)),
                    rank=rank,
                    world_size=2,
                    device=f"cuda:{rank}",
                )
                setter.assert_called_once()
                torch.testing.assert_close(setter.call_args.args[0], markers[rank])
                assert setter.call_args.args[1] == torch.device(f"cuda:{rank}")
        from decoderlab.runtime import rng

        getter = Mock(return_value=markers[1])
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "get_rng_state", getter)
            captured = rng.capture_rng("cuda:1")
        getter.assert_called_once_with(torch.device("cuda:1"))
        torch.testing.assert_close(captured["cuda"], markers[1])
        for rank in range(2):
            restore_rank_rng(snapshots, rank, 2)
            assert random.random() == expected[rank][0]
            assert np.random.random() == expected[rank][1]
            assert torch.equal(torch.rand(3), expected[rank][2])
            np.testing.assert_array_equal(np.random.normal(size=3), expected[rank][3])
        with pytest.raises(ValueError, match="world size"):
            restore_rank_rng(snapshots, 0, 1)
        for invalid_rank in (-1, 2):
            with pytest.raises(ValueError):
                restore_rank_rng(snapshots, invalid_rank, 2)
        from decoderlab.runtime.rng import set_seed

        set_seed(83)
        first = random.random(), np.random.random()
        set_seed(83)
        assert (random.random(), np.random.random()) == first
    finally:
        restore_rank_rng([original], 0, 1)


@pytest.mark.gpu
def test_single_cuda_rng_continues_through_portable_checkpoint(bundle):
    device = "cuda:0"
    original = capture_rng(device)
    try:
        torch.manual_seed(139)
        bundle.model.to(device)
        snapshots = gather_rng(device)
        assert len(snapshots) == 1 and snapshots[0]["cuda"] is not None
        # Direct-save fallback must capture the same real generator state.
        bundle.save()
        state = load_checkpoint(bundle.path, "cpu")[3]
        torch.testing.assert_close(
            state["rng_state_by_rank"][0]["cuda"], snapshots[0]["cuda"]
        )
        expected = torch.rand(16, device=device)
        expected_dropout = torch.nn.functional.dropout(
            torch.ones(64, device=device), p=0.3, training=True
        )
        torch.rand(31, device=device)
        restore_rng_state(parse_resume_state(state), device=device)
        assert torch.equal(torch.rand(16, device=device), expected)
        assert torch.equal(
            torch.nn.functional.dropout(
                torch.ones(64, device=device), p=0.3, training=True
            ),
            expected_dropout,
        )
        # The legacy list path is separately supported on the single current GPU.
        legacy = parse_resume_state(state)
        legacy.rng_state_by_rank = None
        legacy.cuda_rng_state = [snapshots[0]["cuda"]]
        restore_rng_state(legacy, device="cuda")
        assert torch.equal(torch.rand(16, device=device), expected)
    finally:
        restore_rank_rng([original], 0, 1, device)


def _gloo_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=20),
    )
    try:
        torch.manual_seed(100 + rank)
        random.seed(100 + rank)
        np.random.seed(100 + rank)
        snapshots = gather_rng("cpu")
        expected = (torch.rand(4), random.random(), np.random.random())
        restore_rank_rng(snapshots, rank, 2)
        assert torch.equal(torch.rand(4), expected[0])
        assert random.random() == expected[1]
        assert np.random.random() == expected[2]
        from decoderlab.training.checkpoint import _write_outcome

        with pytest.raises(RuntimeError, match="simulated"):
            _write_outcome(OSError("simulated write error") if rank == 0 else None)
        torch.save({"rank": rank, "rng": snapshots[rank]["torch"]}, output + str(rank))
    finally:
        dist.destroy_process_group()


def test_two_cpu_gloo_ranks_collect_and_restore_their_own_rng(tmp_path, monkeypatch):
    # In-process collective contract complements the real spawned integration.
    from decoderlab.runtime import rng

    with monkeypatch.context() as patch:
        patch.setattr(rng.dist, "is_available", lambda: True)
        patch.setattr(rng.dist, "is_initialized", lambda: True)
        patch.setattr(rng.dist, "get_world_size", lambda: 2)

        def gather(outputs, local):
            assert outputs == [None, None]
            assert isinstance(local, dict) and "torch" in local
            outputs[:] = [local, {**local, "rank_marker": 1}]

        patch.setattr(rng.dist, "all_gather_object", gather)
        snapshots = rng.gather_rng("cpu")
        assert len(snapshots) == 2 and snapshots[1]["rank_marker"] == 1
        # Collective and CUDA capture routing only; no GPU generator is used.
        from unittest.mock import Mock

        marker = torch.tensor([37], dtype=torch.uint8)
        getter = Mock(return_value=marker)
        patch.setattr(torch.cuda, "get_rng_state", getter)
        captured = rng.gather_rng("cuda:1")
        getter.assert_called_once_with(torch.device("cuda:1"))
        torch.testing.assert_close(captured[0]["cuda"], marker)
    if not dist.is_gloo_available():
        pytest.skip(
            "This PyTorch build does not include the supported CPU Gloo backend"
        )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    context = spawn(
        _gloo_worker,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "rank")),
        nprocs=2,
        join=False,
    )
    assert isinstance(context, ProcessContext)
    deadline = time.monotonic() + 45
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError("CPU Gloo RNG test exceeded deadline")
    finally:
        for process in context.processes:
            assert process is not None
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    left = torch.load(tmp_path / "rank0", weights_only=True)
    right = torch.load(tmp_path / "rank1", weights_only=True)
    assert not torch.equal(left["rng"], right["rng"])


@pytest.mark.parametrize("skipped", [False, True])
def test_scaler_skip_accounting_keeps_consumed_token_schedule(skipped):
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    parameter.grad = torch.ones_like(parameter)

    class Scaler:
        scale = 8.0

        def is_enabled(self):
            return True

        def get_scale(self):
            return self.scale

        def step(self, optimizer):
            if not skipped:
                optimizer.step()

        def update(self):
            if skipped:
                self.scale /= 2

    applied = apply_optimizer_step(optimizer, Scaler())
    assert applied is not skipped
    assert float(parameter.detach()) == pytest.approx(1.0 if skipped else 0.9)
    context = SimpleNamespace(
        state=TrainingState(0, 0, float("inf")),
        global_tokens_per_step=64,
        last_update_applied=applied,
    )
    TrainingContext.advance_step(cast(Any, context))
    assert context.state.step == 1 and context.state.tokens_seen == 64
    assert context.state.optimizer_updates == int(not skipped)
    assert context.state.skipped_updates == int(skipped)
    assert context.last_update_applied is None
    context.state.optimizer_updates, context.state.skipped_updates = 7, 3
    for result in (True, False, None):
        context.last_update_applied = result
        TrainingContext.advance_step(cast(Any, context))
        assert context.last_update_applied is None
    assert context.state.optimizer_updates == 8
    assert context.state.skipped_updates == 4
    assert context.state.step == 4 and context.state.tokens_seen == 256


def test_cpu_context_does_not_validate_an_unused_cuda_device(monkeypatch):
    import decoderlab.runtime.distributed as ddp

    monkeypatch.setattr(
        ddp, "initialize_ddp", lambda **kwargs: ddp.DistributedContext(False, 0, 0, 1)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(
        ddp,
        "validate_cuda_rank",
        lambda: pytest.fail("CPU setup touched CUDA rank validation"),
    )
    assert ddp.create_distributed_context().enabled is False
    from unittest.mock import Mock

    for backend in ("gloo", "nccl"):
        context = ddp.DistributedContext(True, 1, 1, 2)
        initialize = Mock(return_value=context)
        validate = Mock()
        monkeypatch.setattr(ddp, "initialize_ddp", initialize)
        monkeypatch.setattr(ddp.dist, "get_backend", lambda backend=backend: backend)
        monkeypatch.setattr(ddp, "validate_cuda_rank", validate)
        assert ddp.create_distributed_context(backend=backend) is context
        initialize.assert_called_once_with(backend=backend)
        assert validate.call_count == int(backend == "nccl")


def test_failed_torch_save_leaves_loadable_previous_checkpoint(bundle, monkeypatch):
    from unittest.mock import Mock

    from decoderlab.runtime.distributed import DistributedContext
    from decoderlab.training import checkpoint as adapter

    snapshots = [{**capture_rng(), "rank": rank} for rank in (0, 1)]
    gather = Mock(return_value=snapshots)
    monkeypatch.setattr(adapter, "gather_rng", gather)
    context: Any = SimpleNamespace(
        raw_model=bundle.model,
        tokenizer=bundle.tokenizer,
        gpt_config=bundle.model_config,
        train_config=bundle.config,
        optimizer=bundle.optimizer,
        lr_scheduler=bundle.scheduler,
        scaler=bundle.scaler,
        out_dir=bundle.path,
        step=3,
        tokens_seen=12,
        best_val_loss=0.5,
        device="cpu",
        distributed=DistributedContext(False, 0, 0, 1),
        train_ds=SimpleNamespace(identity={"split": "train"}, state_dict=lambda: None),
        val_ds=SimpleNamespace(identity={"split": "val"}),
        profiler=Mock(),
        state=SimpleNamespace(
            optimizer_updates=7, skipped_updates=3, update_accounting_source="tracked"
        ),
    )
    logger = Mock()
    adapter.save_training_checkpoint(context, logger)
    gather.assert_called_once_with(context.device)
    payload = torch.load(bundle.path / "latest.pt", weights_only=True)
    assert [item["rank"] for item in payload["rng_state_by_rank"]] == [0, 1]
    assert (
        payload["optimizer_updates"],
        payload["skipped_updates"],
        payload["update_accounting_source"],
    ) == (7, 3, "tracked")
    logger.checkpoint.assert_called_once_with(context=context, path=bundle.path)
    adapter.save_best_checkpoint(context)
    best = torch.load(bundle.path / "best.pt", weights_only=True)
    assert best["step"] == 3 and best["best_val_loss"] == 0.5
    assert "artifact_files" in best and "tokenizer_sha256" in best
    previous = sha256_file(bundle.path / "latest.pt")
    bundle.config.learning_rate = 0.001

    def fail(state, path):
        path.write_bytes(b"partial")
        raise OSError("disk failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk failure"):
        bundle.save()
    assert sha256_file(bundle.path / "latest.pt") == previous
    assert load_checkpoint(bundle.path, "cpu")[1].learning_rate == 0.0003
    for save in (
        lambda: adapter.save_training_checkpoint(context, logger),
        lambda: adapter.save_best_checkpoint(context),
    ):
        logger.reset_mock()
        context.profiler.reset_mock()
        with pytest.raises(RuntimeError, match="disk failure"):
            save()
        context.profiler.stop_checkpoint.assert_called_once_with()
        logger.checkpoint.assert_not_called()


def test_sidecar_traversal_is_rejected(bundle):
    path = bundle.path / "latest.pt"
    state = torch.load(path, weights_only=True)
    state["artifact_files"]["config"]["path"] = "../config.yaml"
    torch.save(state, path)
    with pytest.raises(ValueError, match="escapes"):
        load_checkpoint(bundle.path, "cpu")


def test_legacy_skip_total_remains_unknown_after_new_attempt():
    context = SimpleNamespace(
        state=TrainingState(
            152588, 10000007168, 3.0, optimizer_updates=152531, skipped_updates=None
        ),
        global_tokens_per_step=65536,
        last_update_applied=False,
    )
    TrainingContext.advance_step(cast(Any, context))
    assert context.state.optimizer_updates == 152531
    assert context.state.skipped_updates is None
    assert context.state.tokens_seen == 10000072704
