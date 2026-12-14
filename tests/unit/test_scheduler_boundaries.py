"""Known schedule values and continuation, independent of the training loop."""

import pytest
import torch

from decoderlab.training.lr_scheduler import WarmupCosineScheduler


def scheduler():
    first, second = (
        torch.nn.Parameter(torch.tensor(1.0)),
        torch.nn.Parameter(torch.tensor(2.0)),
    )
    optimizer = torch.optim.SGD(
        [{"params": [first], "lr": 1.0}, {"params": [second], "lr": 0.5}]
    )
    return WarmupCosineScheduler(optimizer, warmup_steps=2, total_steps=6, min_lr=0.1)


def test_warmup_cosine_midpoint_and_floor_in_both_parameter_groups():
    schedule = scheduler()
    assert schedule.get_last_lr() == pytest.approx([0.5, 0.25])
    schedule.step()
    assert schedule.get_last_lr() == pytest.approx([1.0, 0.5])
    schedule.step()
    assert schedule.get_last_lr() == pytest.approx([1.0, 0.5])
    schedule.step()
    schedule.step()
    assert schedule.get_last_lr() == pytest.approx([0.55, 0.3])
    for _ in range(5):
        schedule.step()
    assert schedule.get_last_lr() == pytest.approx([0.1, 0.1])
    for warmup, total, expected in [
        (1, 4, [1.0, 1.0]),
        (1, 1, [1.0, 0.1]),
        (0, 0, [0.1, 0.1]),
    ]:
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        short = WarmupCosineScheduler(
            optimizer, warmup_steps=warmup, total_steps=total, min_lr=0.1
        )
        assert short.get_last_lr() == [expected[0]]
        short.step()
        assert short.get_last_lr() == [expected[1]]


def test_restore_keeps_next_learning_rates_identical():
    original = scheduler()
    for _ in range(3):
        original.step()
    restored = scheduler()
    restored.load_state_dict(original.state_dict())
    for _ in range(5):
        original.step()
        restored.step()
        assert original.get_last_lr() == restored.get_last_lr()


def test_mismatched_parameter_groups_are_not_silently_truncated():
    original = scheduler()
    state = original.state_dict()
    state["base_lrs"] = [1.0]
    with pytest.raises(ValueError, match="zip"):
        original.load_state_dict(state)


def test_token_schedule_uses_exact_next_boundaries_and_final_evaluation():
    from decoderlab.training.scheduling import TokenScheduler, get_next_boundary

    # Independent known values expose fractional division and off-by-one errors.
    cases = [
        (0, 64, 64),
        (63, 64, 64),
        (64, 64, 128),
        (65, 64, 128),
        (129, 64, 192),
        (0, 1, 1),
    ]
    for current, interval, expected in cases:
        assert get_next_boundary(current, interval) == expected
    for invalid in (0, -1):
        with pytest.raises(ValueError):
            get_next_boundary(0, invalid)

    schedule = TokenScheduler.create(63, eval_interval=64, checkpoint_interval=128)
    assert (schedule.next_eval_tokens, schedule.next_checkpoint_tokens) == (64, 128)
    assert not schedule.should_evaluate(63, 1000)
    assert schedule.should_evaluate(64, 1000)
    assert not schedule.should_checkpoint(127, 1000)
    assert schedule.should_checkpoint(128, 1000)
    # The final token budget forces both operations before the periodic boundary.
    assert schedule.should_evaluate(63, 63)
    assert schedule.should_checkpoint(63, 63)

    class BoundedTokenCount(int):
        def __init__(self, value):
            self.remaining = 64

        def __ge__(self, other):
            # A generous bound catches nontermination without wall-clock timing.
            assert self.remaining > 0, "Scheduler boundary failed to advance"
            self.remaining -= 1
            return super().__ge__(other)

    schedule.advance_evaluation(BoundedTokenCount(193))
    schedule.advance_checkpoint(BoundedTokenCount(300))
    assert schedule.next_eval_tokens == 256
    assert schedule.next_checkpoint_tokens == 384
    from decoderlab.config import TrainConfig
    from decoderlab.training.factory import build_lr_scheduler

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.tensor(1.0))], lr=0.1)
    config = TrainConfig(train_tokens=13)
    config.lr_scheduler.warmup_tokens = 5
    for total, per_step, expected_total, expected_warmup in [
        (13, 4, 4, 2),
        (1, 1, 1, 5),
        (1, 4, 1, 2),
    ]:
        value = build_lr_scheduler(optimizer, config, per_step, total_tokens=total)
        assert (value.total_steps, value.warmup_steps) == (
            expected_total,
            expected_warmup,
        )
    zero = build_lr_scheduler(optimizer, config, 4, warmup_tokens=0)
    assert zero.warmup_steps == 0
    for total, per_step in [(0, 4), (-1, 4), (13, 0), (13, -1)]:
        with pytest.raises(ValueError):
            build_lr_scheduler(optimizer, config, per_step, total_tokens=total)
