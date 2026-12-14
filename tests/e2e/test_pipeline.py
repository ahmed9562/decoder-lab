import json
import math
from pathlib import Path

import pytest
import torch

from decoderlab.api import (
    GPTConfig,
    ResumeConfig,
    TrainConfig,
    evaluate_checkpoint,
    generate,
    prepare_data,
    train,
)
from decoderlab.checkpoints.loading import load_checkpoint
from decoderlab.config import LRResumeConfig, SamplingConfig, load_config, save_config
from decoderlab.data.preparation.local import iter_local_text
from decoderlab.runtime.distributed import DistributedContext
from decoderlab.training.resume import create_resume_context


def test_prepare_cli_individual_flags_write_local_train_validation_shards(
    prepared, tmp_path, monkeypatch
):
    from decoderlab.cli.prepare import main

    tokenizer_path, _, _ = prepared
    source = tmp_path / "input.txt"
    source.write_text("A robot reads a story.\n" * 20, encoding="utf-8")
    output = tmp_path / "cli-prepared"
    monkeypatch.setattr(
        "sys.argv",
        [
            "decoderlab-prepare",
            "--input",
            str(source),
            "--tokenizer-path",
            str(tokenizer_path),
            "--output-dir",
            str(output),
            "--validation-every",
            "10",
        ],
    )
    main()
    for split, count in (("train", 18), ("validation", 2)):
        manifest = json.loads((output / split / "manifest.json").read_text())
        assert manifest["num_documents"] == count
        assert manifest["num_tokens"] > 0
        assert len(list((output / split).glob("*.bin"))) == manifest["num_shards"]


@pytest.mark.parametrize("strategy", ["epoch", "random"])
@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("prefetch", [0, 3])
def test_full_pipeline_resume_and_generation(
    prepared, tmp_path, strategy, preload, prefetch
):
    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "checkpoints"),
        batch_size=2,
        preload=preload,
        prefetch_batches=prefetch,
        gradient_accumulation_steps=2,
        train_tokens=128,
        eval_tokens=64,
        checkpoint_tokens=64,
        eval_iters=1,
        device="cpu",
        compile=False,
        profile_performance=True,
        throughput_warmup_tokens=0,
        throughput_interval_tokens=64,
    )
    config.sampling = SamplingConfig(strategy=strategy)
    config.lr_scheduler.warmup_tokens = 64
    model_config = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=16, n_embd=16, n_head=2, n_layer=1
    )
    history = train(model_config, config)
    assert history["tokens"][-1] == 128
    _, _, _, state = load_checkpoint(config.out_dir, "cpu")
    assert state["completed_step"] == 2
    assert state["tokens_seen"] == 128
    assert state["optimizer"]["state"]
    assert state["lr_scheduler"]["step_num"] == 2
    assert state["rng_state"] is not None
    assert (Path(config.out_dir) / "best.pt").is_file()
    scores = evaluate_checkpoint(config.out_dir, device="cpu", eval_iters=1)
    assert all(math.isfinite(value) for value in scores.values())
    assert generate(
        config.out_dir, "Once", 3, temperature=1.0, top_k=5, device="cpu"
    ).startswith("Once")
    # Resetting a schedule requires remaining work, including at the exact
    # completion boundary. Neither rejection may replace the saved checkpoint.
    checkpoint_path = Path(config.out_dir) / "latest.pt"
    saved_checkpoint = checkpoint_path.read_bytes()
    for exhausted_target in (127, 128):
        with pytest.raises(ValueError, match="total_tokens must be positive"):
            create_resume_context(
                ResumeConfig(
                    checkpoint_dir=config.out_dir,
                    device="cpu",
                    train_tokens=exhausted_target,
                    lr_scheduler=LRResumeConfig(reset=True),
                ),
                DistributedContext(False, 0, 0, 1),
            )
        assert checkpoint_path.read_bytes() == saved_checkpoint
    resume = ResumeConfig(
        checkpoint_dir=config.out_dir,
        device="cpu",
        train_tokens=192,
        preload=not preload,
        lr_scheduler=LRResumeConfig(
            reset=True, learning_rate=1e-4, warmup_tokens=0, min_learning_rate=1e-5
        ),
    )
    context = create_resume_context(
        resume, DistributedContext(enabled=False, rank=0, local_rank=0, world_size=1)
    )
    import numpy as np

    assert context.train_config.preload is not preload
    assert isinstance(context.train_ds.shards[0], np.memmap) is preload
    assert isinstance(context.val_ds.shards[0], np.memmap) is preload
    if strategy == "epoch":
        assert context.train_ds.state_dict() == state["sampler_state"]
    elif prefetch:
        assert state["sampler_state"]["kind"] == "random"
        assert context.train_ds.batch_generator is not None
        assert torch.equal(
            context.train_ds.batch_generator.get_state(),
            state["sampler_state"]["rng_state"],
        )
    else:
        assert state["sampler_state"] is None
    assert context.tokens_seen == 128
    assert context.device == "cpu"
    assert context.optimizer.state_dict()["state"]
    assert context.lr_scheduler.get_last_lr() == [1e-4]
    assert context.lr_scheduler.total_steps == 1
    assert context.lr_scheduler.warmup_steps == 0
    assert context.lr_scheduler.min_lr == 1e-5
    omitted = create_resume_context(
        ResumeConfig(
            checkpoint_dir=config.out_dir,
            device=None,
            train_tokens=192,
            lr_scheduler=LRResumeConfig(reset=True),
        ),
        DistributedContext(False, 0, 0, 1),
    )
    assert omitted.lr_scheduler.total_steps == 1
    assert omitted.lr_scheduler.base_lrs == [config.learning_rate]
    assert omitted.lr_scheduler.warmup_steps == 1
    assert omitted.lr_scheduler.min_lr == config.lr_scheduler.min_learning_rate
    assert omitted.device == "cpu"
    assert omitted.train_config.device == "cpu"
    portable_config = tmp_path / "resumed-config.yaml"
    save_config(omitted.gpt_config, omitted.train_config, portable_config)
    reloaded = load_config(portable_config)[1]
    assert reloaded is not None and reloaded.device == "cpu"
    train(resume_config=resume)
    _, _, _, resumed = load_checkpoint(config.out_dir, "cpu")
    assert resumed["tokens_seen"] == 192
    assert resumed["completed_step"] == 3
    assert resumed["lr_scheduler"]["step_num"] == 1
    # Restoration without reset must retain the scheduler and honor overrides.
    next_resume = ResumeConfig(
        checkpoint_dir=config.out_dir,
        device="cpu",
        train_tokens=256,
        lr_scheduler=LRResumeConfig(
            learning_rate=2e-4, warmup_tokens=97, min_learning_rate=2e-5
        ),
    )
    restored = create_resume_context(
        next_resume,
        DistributedContext(enabled=False, rank=0, local_rank=0, world_size=1),
    )
    assert restored.lr_scheduler.step_num == 1
    assert restored.lr_scheduler.base_lrs == [2e-4]
    assert restored.lr_scheduler.warmup_steps == 2
    assert restored.lr_scheduler.min_lr == 2e-5
    assert torch.equal(torch.get_rng_state(), resumed["rng_state"])


def test_prepare_refuses_existing_output_and_discards_empty_split(prepared, tmp_path):
    path, _, data = prepared
    with pytest.raises(FileExistsError):
        prepare_data(path, data)
    source = tmp_path / "one.txt"
    source.write_text("Just one document", encoding="utf-8")
    destination = tmp_path / "incomplete"
    with pytest.raises(ValueError, match="empty train or validation"):
        prepare_data(path, destination, input_path=source, validation_every=2)
    assert not destination.exists()
    assert not list(tmp_path.glob(".incomplete.tmp-*"))


def test_local_input_validation(tmp_path):
    source = tmp_path / "invalid.jsonl"
    for invalid in ('{"text": 2}', '{"other": "missing text"}', '["not a record"]'):
        source.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError, match="Line 1 needs a string text field"):
            list(iter_local_text(source))
    source.write_text('\n{"text":"first"}\n\n{"text":"second"}\n', encoding="utf-8")
    assert list(iter_local_text(source, max_documents=1)) == ["first"]
    assert list(iter_local_text(source)) == ["first", "second"]
    with pytest.raises(ValueError, match="max_documents must be positive"):
        list(iter_local_text(source, max_documents=0))
    with pytest.raises(ValueError, match=".txt or .jsonl"):
        list(iter_local_text(tmp_path / "unsupported.csv"))


def test_example_configs_load():
    root = Path(__file__).resolve().parents[2]
    model, training, resume = load_config(root / "configs/default.yaml")
    assert model is not None
    assert model.vocab_size > 0 and training is not None and resume is None
    assert load_config(root / "configs/resume_default.yaml")[2] is not None


@pytest.mark.parametrize("strategy", ["epoch", "random"])
def test_resumed_training_update_matches_uninterrupted(prepared, tmp_path, strategy):
    from decoderlab.checkpoints.saving import save_checkpoint
    from decoderlab.training.initialization import create_fresh_context
    from decoderlab.training.step import training_step

    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "exact-resume"),
        learning_rate=0.0007,
        weight_decay=0.03,
        betas=(0.8, 0.91),
        batch_size=2,
        gradient_accumulation_steps=2,
        train_tokens=256,
        device="cpu",
        compile=False,
        sampling=SamplingConfig(strategy=strategy),
    )
    config.lr_scheduler.warmup_tokens = 64
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=16,
        n_embd=16,
        n_head=2,
        n_layer=1,
        dropout=0.1,
    )
    distributed = DistributedContext(enabled=False, rank=0, local_rank=0, world_size=1)
    uninterrupted = create_fresh_context(model, config, distributed)
    from decoderlab.training.factory import build_optimizer

    # Observe construction before the scheduler legitimately sets its own LR.
    initial_optimizer = build_optimizer(uninterrupted.raw_model, config, "cpu")
    assert initial_optimizer.param_groups[0]["lr"] == 0.0007
    group = uninterrupted.optimizer.param_groups[0]
    assert group["weight_decay"] == 0.03 and group["betas"] == (0.8, 0.91)
    assert uninterrupted.lr_scheduler.base_lrs == [0.0007]
    training_step(uninterrupted)
    uninterrupted.advance_step()
    save_checkpoint(
        uninterrupted.raw_model,
        uninterrupted.tokenizer,
        model,
        config,
        uninterrupted.optimizer,
        uninterrupted.lr_scheduler,
        uninterrupted.scaler,
        config.out_dir,
        uninterrupted.step,
        uninterrupted.tokens_seen,
        uninterrupted.best_val_loss,
        sampler_state=(
            uninterrupted.train_ds.state_dict() if strategy == "epoch" else None
        ),
    )
    expected_loss = training_step(uninterrupted)
    expected_weights = {
        key: value.clone()
        for key, value in uninterrupted.raw_model.state_dict().items()
    }
    with pytest.warns(
        RuntimeWarning, match="Legacy checkpoint has no dataset content identity"
    ):
        resumed = create_resume_context(
            ResumeConfig(checkpoint_dir=config.out_dir, device="cpu", train_tokens=256),
            distributed,
        )
    actual_loss = training_step(resumed)
    assert torch.equal(expected_loss, actual_loss)
    for key, weight in resumed.raw_model.state_dict().items():
        assert torch.equal(weight, expected_weights[key]), key
    assert uninterrupted.lr_scheduler.state_dict() == resumed.lr_scheduler.state_dict()
    checkpoint_path = Path(config.out_dir) / "latest.pt"
    saved = torch.load(checkpoint_path, weights_only=True)
    saved.update(
        optimizer_updates=7, skipped_updates=3, update_accounting_source="tracked"
    )
    torch.save(saved, checkpoint_path)
    with pytest.warns(RuntimeWarning, match="Legacy checkpoint has no dataset"):
        tracked = create_resume_context(
            ResumeConfig(checkpoint_dir=config.out_dir, device="cpu", train_tokens=256),
            distributed,
        )
    assert (
        tracked.state.optimizer_updates,
        tracked.state.skipped_updates,
        tracked.state.update_accounting_source,
    ) == (7, 3, "tracked")
    for key in ("optimizer_updates", "skipped_updates", "update_accounting_source"):
        saved.pop(key)
    initial_optimizer = saved["optimizer"]
    import copy

    for kind in ("consistent", "ambiguous", "empty"):
        saved["optimizer"] = copy.deepcopy(initial_optimizer)
        states = list(saved["optimizer"]["state"].values())
        if kind == "ambiguous":
            states[0]["step"] = torch.tensor(2.0)
        elif kind == "empty":
            saved["optimizer"]["state"] = {}
        torch.save(saved, checkpoint_path)
        with pytest.warns(RuntimeWarning, match="Legacy checkpoint has no dataset"):
            inferred = create_resume_context(
                ResumeConfig(
                    checkpoint_dir=config.out_dir, device="cpu", train_tokens=256
                ),
                distributed,
            )
        assert inferred.state.optimizer_updates == (1 if kind == "consistent" else None)
        assert inferred.state.update_accounting_source == (
            "legacy_optimizer_state" if kind == "consistent" else "unknown"
        )


def test_hellaswag_training_resume_and_toggle(prepared, tmp_path):
    import copy

    from decoderlab.config import HellaSwagConfig, HellaSwagOverrides

    tokenizer_path, tokenizer, data = prepared
    benchmark = tmp_path / "hellaswag.jsonl"
    row = {
        "activity_label": "story",
        "ctx_a": "Once upon a time",
        "ctx_b": "a robot",
        "endings": ["read a story", "read the moon", "a little sun", "the time"],
        "label": 0,
    }
    benchmark.write_text(
        json.dumps(row) + "\n" + json.dumps(dict(row, label="1")) + "\n"
    )
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "enabled"),
        device="cpu",
        compile=False,
        batch_size=2,
        train_tokens=80,
        eval_tokens=48,
        eval_iters=1,
        checkpoint_tokens=32,
        hellaswag=HellaSwagConfig(
            enabled=True,
            path=str(benchmark),
            interval_tokens=32,
            max_examples=2,
            batch_size=4,
        ),
    )
    config.lr_scheduler.warmup_tokens = 0
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=8,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0.1,
    )
    history = train(model, config)
    assert history["hellaswag_tokens"] == [32, 64, 80]
    assert history["hellaswag_examples"] == [2, 2, 2]
    assert history["hellaswag_step"] == [2, 4, 5]
    assert (
        len(history["hellaswag_accuracy"])
        == len(history["hellaswag_accuracy_norm"])
        == 3
    )
    assert history["tokens"] == [48, 80]
    _, _, _, enabled = load_checkpoint(config.out_dir, "cpu")
    other = copy.deepcopy(config)
    other.out_dir = str(tmp_path / "disabled")
    other.hellaswag.enabled = False
    no_benchmark = train(copy.deepcopy(model), other)
    assert "hellaswag_tokens" not in no_benchmark
    _, _, _, disabled = load_checkpoint(other.out_dir, "cpu")
    # Evaluation neither advances training sampler nor consumes dropout RNG.
    assert enabled["sampler_state"] == disabled["sampler_state"]
    assert torch.equal(enabled["rng_state"], disabled["rng_state"])
    for key in enabled["model"]:
        assert torch.equal(enabled["model"][key], disabled["model"][key]), key
    resume = ResumeConfig(
        checkpoint_dir=config.out_dir,
        device="cpu",
        train_tokens=112,
        hellaswag=HellaSwagOverrides(enabled=False),
    )
    assert "hellaswag_tokens" not in train(resume_config=resume)
    resume.train_tokens = 144
    resume.hellaswag.enabled = True
    assert train(resume_config=resume)["hellaswag_tokens"] == [128, 144]
    scores = evaluate_checkpoint(config.out_dir, device="cpu", eval_iters=1)
    assert scores["hellaswag_examples"] == 2
    assert "hellaswag_examples" not in evaluate_checkpoint(
        config.out_dir, device="cpu", eval_iters=1, hellaswag=False
    )
    events = [
        json.loads(line)
        for line in (Path(config.out_dir) / "metrics.jsonl").read_text().splitlines()
    ]
    benchmarks = [event for event in events if event["event"] == "hellaswag"]
    assert [event["tokens_seen"] for event in benchmarks] == [32, 64, 80, 128, 144]
    assert all(len(event["dataset_sha256"]) == 64 for event in benchmarks)


@pytest.mark.parametrize("warmup", [0, 96])
def test_profile_windows_include_benchmark_and_final_step_work(
    prepared, tmp_path, warmup
):
    from decoderlab.config import HellaSwagConfig

    tokenizer_path, tokenizer, data = prepared
    path = tmp_path / "hellaswag.jsonl"
    row = {
        "activity_label": "story",
        "ctx_a": "Once upon a time",
        "ctx_b": "a robot",
        "endings": ["read a story", "read the moon", "a little sun", "the time"],
        "label": 0,
    }
    path.write_text(json.dumps(row) + "\n")
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "profile"),
        device="cpu",
        compile=False,
        batch_size=2,
        train_tokens=96,
        eval_tokens=32,
        eval_iters=1,
        checkpoint_tokens=32,
        profile_performance=True,
        throughput_warmup_tokens=warmup,
        throughput_interval_tokens=32,
        hellaswag=HellaSwagConfig(
            enabled=True, path=str(path), interval_tokens=32, max_examples=1
        ),
    )
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_embd=8, n_head=2, n_layer=1
    )
    train(model, config)
    records = [
        json.loads(line)
        for line in (Path(config.out_dir) / "metrics.jsonl").read_text().splitlines()
    ]
    windows = [record for record in records if record["event"] == "performance"]
    complete = next(record for record in records if record["event"] == "run_complete")
    assert [window["profiled_tokens"] for window in windows] == (
        [32, 32, 32] if warmup == 0 else []
    )
    assert [window["final"] for window in windows] == (
        [False, False, True] if warmup == 0 else []
    )
    for window in windows:
        assert window["hellaswag_seconds"] > 0
        assert window["evaluation_seconds"] >= window["hellaswag_seconds"]
        assert window["evaluation_seconds"] == pytest.approx(
            window["loss_evaluation_seconds"] + window["hellaswag_seconds"]
        )
        boundary = [
            record["event"]
            for record in records
            if record.get("tokens_seen") == window["tokens_seen"]
        ]
        assert boundary.index("hellaswag") < boundary.index("performance")
        assert boundary.index("checkpoint") < boundary.index("performance")
    assert complete["profiled_tokens"] == (96 if warmup == 0 else 0)
    assert complete["hellaswag_seconds"] == pytest.approx(
        sum(window["hellaswag_seconds"] for window in windows)
    )


@pytest.mark.parametrize("strategy", ["epoch", "random"])
def test_prefetch_resume_matches_uninterrupted_model(prepared, tmp_path, strategy):
    tokenizer_path, tokenizer, data = prepared

    def config(name, budget):
        result = TrainConfig(
            tokenizer_path=str(tokenizer_path),
            tokens_path=str(data),
            out_dir=str(tmp_path / name),
            batch_size=2,
            gradient_accumulation_steps=2,
            train_tokens=budget,
            eval_tokens=64,
            checkpoint_tokens=64,
            eval_iters=1,
            device="cpu",
            profile_performance=False,
            prefetch_batches=3,
            sampling=SamplingConfig(strategy=strategy),
        )
        # Keep LR identical regardless of the split run's initial token target.
        result.lr_scheduler.warmup_tokens = 0
        result.lr_scheduler.min_learning_rate = result.learning_rate
        return result

    model = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=16,
        n_embd=16,
        n_head=2,
        n_layer=1,
        dropout=0.1,
    )
    full, split = config("full", 192), config("split", 128)
    train(model, full)
    train(model, split)
    # Disable prefetch on resume: unread batches must be regenerated, not skipped.
    resume = ResumeConfig(
        checkpoint_dir=split.out_dir, device="cpu", train_tokens=192, prefetch_batches=0
    )
    train(resume_config=resume)
    _, _, _, full_state = load_checkpoint(full.out_dir, "cpu")
    _, _, _, split_state = load_checkpoint(split.out_dir, "cpu")
    assert full_state["tokens_seen"] == split_state["tokens_seen"] == 192
    for name, value in full_state["model"].items():
        assert torch.equal(value, split_state["model"][name]), name


def test_resume_rejects_changed_data_even_if_manifest_is_updated(prepared, tmp_path):
    import numpy as np

    from decoderlab.checkpoints.io import sha256_file
    from decoderlab.training.checkpoint import save_training_checkpoint
    from decoderlab.training.initialization import create_fresh_context
    from decoderlab.training.logger import NullTrainingLogger

    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "checkpoint"),
        device="cpu",
        batch_size=2,
        train_tokens=64,
    )
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_embd=8, n_head=2, n_layer=1
    )
    distributed = DistributedContext(False, 0, 0, 1)
    context = create_fresh_context(model, config, distributed)
    save_training_checkpoint(context, NullTrainingLogger())
    # Same filename/count/size and a self-consistent replacement manifest.
    path = next((data / "train").glob("*.bin"))
    values = np.fromfile(path, dtype="uint16")
    values[0] = (int(values[0]) + 1) % tokenizer.vocab_size
    # Close mappings before file mutation on Windows by releasing the context.
    del context
    values.tofile(path)
    manifest_path = data / "train/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for shard in manifest["shards"]:
        if shard["name"] == path.name:
            shard["sha256"] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Resume dataset identity"):
        create_resume_context(
            ResumeConfig(checkpoint_dir=config.out_dir, device="cpu", train_tokens=128),
            distributed,
        )
