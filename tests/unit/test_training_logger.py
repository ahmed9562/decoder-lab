from __future__ import annotations

from io import StringIO
from types import SimpleNamespace
from typing import cast

import pytest

from decoderlab.observability.metrics import TrainingProfile
from decoderlab.training.context import TrainingContext
from decoderlab.training.logger import TrainingLogger
from tests.helpers import context_for_dashboard


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_startup_gpu_details_follow_selected_device(
    tmp_path, monkeypatch, capsys, device
):
    import torch

    from decoderlab.config import GPTConfig, TrainConfig

    queried = []

    def device_name(selected):
        assert device == "cuda:1", "CPU logging must not initialize CUDA"
        queried.append(str(selected))
        return "selected GPU"

    # Exercise routing with a visible GPU without executing CUDA operations.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", device_name)
    context = cast(
        TrainingContext,
        SimpleNamespace(
            device=device,
            train_config=TrainConfig(),
            gpt_config=GPTConfig(37, 16, 24, 3, 2, 0.0),
            raw_model=SimpleNamespace(num_parameters=lambda: 123),
            tokenizer=SimpleNamespace(vocab_size=37),
            step=0,
            tokens_seen=0,
        ),
    )
    logger = TrainingLogger(tmp_path)
    events = []
    monkeypatch.setattr(
        logger, "_write_event", lambda name, **fields: events.append(fields)
    )
    try:
        logger.run_start(context=context, train_tokens=32, tokens_per_step=32)
    finally:
        logger.close()
    assert queried == (["cuda:1", "cuda:1"] if device == "cuda:1" else [])
    assert events[0]["gpu"] == ("selected GPU" if device == "cuda:1" else None)
    assert ("GPU            : selected GPU" in capsys.readouterr().out) == (
        device == "cuda:1"
    )


def test_dashboard_shows_training_rate_and_all_performance_timings(
    tmp_path,
):
    logger = TrainingLogger(
        tmp_path,
        profile_performance=True,
    )
    logger._latest_tokens_per_second = 15.0
    logger._latest_performance = TrainingProfile(
        tokens=100,
        total_seconds=10.0,
        training_seconds=5.0,
        data_seconds=0.2,
        forward_seconds=1.0,
        backward_seconds=2.0,
        optimizer_seconds=0.5,
        evaluation_seconds=3.0,
        checkpoint_seconds=0.3,
    )
    logger._latest_peak_memory_allocated = 2.76
    logger._latest_peak_memory_reserved = 10.0
    context = cast(
        TrainingContext,
        SimpleNamespace(
            optimizer=SimpleNamespace(
                param_groups=[{"lr": 3e-5}],
            ),
            step=1,
            tokens_seen=100,
        ),
    )

    try:
        lines = logger._build_dashboard(
            context=context,
            train_tokens=200,
        )
    finally:
        logger.close()

    assert "Throughput: 15 tok/s" in lines
    assert "  Training rate : 20 tok/s" in lines
    assert "  End-to-end rate: 10 tok/s" in lines
    assert "  Training (incl. data): 5.00s" in lines
    assert any(
        line.strip().startswith("Data prep") and line.endswith("0.20s")
        for line in lines
    )
    assert any(
        line.strip().startswith("Transfer/wait") and line.endswith("0.00s")
        for line in lines
    )
    assert any(
        line.strip().startswith("Optimizer") and line.endswith("0.50s")
        for line in lines
    )
    assert ("  PyTorch VRAM peak (alloc/resv): 2.76/10.00 GiB") in lines


def test_dashboard_hides_detailed_performance_when_disabled(
    tmp_path,
):
    logger = TrainingLogger(tmp_path)
    logger._latest_tokens_per_second = 123.4
    context = cast(
        TrainingContext,
        SimpleNamespace(
            optimizer=SimpleNamespace(
                param_groups=[{"lr": 3e-5}],
            ),
            step=1,
            tokens_seen=100,
        ),
    )

    try:
        lines = logger._build_dashboard(
            context=context,
            train_tokens=200,
        )
    finally:
        logger.close()

    assert "Throughput: 123 tok/s" in lines
    assert "LATEST PERFORMANCE" not in lines
    assert not any("VRAM" in line for line in lines)


def test_notebook_dashboard_output_is_compact_and_has_no_ansi(
    tmp_path,
    monkeypatch,
):
    output = StringIO()
    monkeypatch.setattr("sys.stdout", output)
    logger = TrainingLogger(tmp_path)
    logger._interactive_terminal = False

    try:
        logger._draw_dashboard(
            [
                "DECODER LAB TRAINING — LIVE",
                "",
                "Step      : 1",
            ]
        )
    finally:
        logger.close()

    rendered = output.getvalue()
    assert rendered.startswith("-" * logger.DASHBOARD_WIDTH)
    assert "\x1b" not in rendered
    assert "\n\n" not in rendered


def test_colab_and_kaggle_are_not_treated_as_interactive(
    monkeypatch,
):
    class InteractiveOutput(StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdout", InteractiveOutput())
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_ID", raising=False)

    for variable in (
        "COLAB_RELEASE_TAG",
        "KAGGLE_KERNEL_RUN_TYPE",
        "KAGGLE_KERNEL_ID",
    ):
        monkeypatch.setenv(variable, "test")
        assert not TrainingLogger._detect_interactive_terminal()
        monkeypatch.delenv(variable)


@pytest.mark.parametrize(
    "val_loss, expected",
    [(None, "pending"), (0.0, "1.00"), (1.5, "4.48"), (1000.0, "inf")],
)
def test_live_and_validation_perplexity_use_their_own_losses(
    tmp_path, val_loss, expected
):
    logger = TrainingLogger(tmp_path)
    logger._latest_loss = 9.0
    logger._latest_train_loss = 2.0 if val_loss is not None else None
    logger._latest_val_loss = val_loss
    try:
        lines = logger._build_dashboard(
            context=context_for_dashboard(), train_tokens=200
        )
    finally:
        logger.close()
    loss = lines.index("Loss      : 9.0000")
    assert lines[loss + 1] == "PPL       : 8103.08"
    evaluation_loss = (
        "  Loss eval  : pending"
        if val_loss is None
        else f"  Val loss   : {val_loss:.4f}"
    )
    assert lines[lines.index(evaluation_loss) + 1] == f"  Val PPL    : {expected}"


@pytest.mark.parametrize(
    "live_loss, expected",
    [(None, "pending"), (0.0, "1.00"), (1.5, "4.48"), (1000.0, "inf")],
)
def test_progress_perplexity_tracks_live_loss(tmp_path, live_loss, expected):
    logger = TrainingLogger(tmp_path)
    logger._latest_loss = live_loss
    logger._latest_val_loss = 2.0
    try:
        lines = logger._build_dashboard(
            context=context_for_dashboard(), train_tokens=200
        )
    finally:
        logger.close()
    loss_row = next(i for i, line in enumerate(lines) if line.startswith("Loss      :"))
    assert lines[loss_row + 1] == f"PPL       : {expected}"
