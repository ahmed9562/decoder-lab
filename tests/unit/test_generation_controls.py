"""Numerical generation contracts, including masking, batch isolation and EOS."""

import math
from unittest.mock import Mock

import pytest
import torch

from decoderlab.config import GPTConfig, TrainConfig
from decoderlab.generation import GenerationConfig
from decoderlab.generation.processors import (
    FrequencyPenaltyProcessor,
    PresencePenaltyProcessor,
    RepetitionPenaltyProcessor,
)
from decoderlab.generation.sampling import GreedySampler, sample_next_token
from decoderlab.generation.warpers import (
    MinPWarper,
    TemperatureWarper,
    TopKWarper,
    TopPWarper,
)
from decoderlab.model import DecoderLab, RoPE


def test_nucleus_keeps_threshold_crossing_token_and_batch_order():
    # Cumulative mass reaches .7 after two tokens in the first row, one in the second.
    logits = torch.tensor([[0.1, 0.4, 0.3, 0.2], [0.1, 0.1, 0.7, 0.1]]).log()
    original = logits.clone()
    filtered = TopPWarper(0.65)(logits)
    assert torch.isfinite(filtered).tolist() == [
        [False, True, True, False],
        [False, False, True, False],
    ]
    torch.testing.assert_close(logits, original)
    assert torch.isfinite(TopPWarper()(logits)).any(dim=-1).all()
    exact = torch.tensor([[0.5, 0.25, 0.125, 0.125]]).log()
    assert torch.isfinite(TopPWarper(0.5)(exact)).tolist() == [
        [True, True, False, False]
    ]


def test_min_p_uses_relative_max_probability_in_each_row():
    logits = torch.tensor([[0.6, 0.25, 0.1, 0.05], [0.1, 0.21, 0.29, 0.4]]).log()
    assert torch.isfinite(MinPWarper(0.5)(logits)).tolist() == [
        [True, False, False, False],
        [False, True, True, True],
    ]
    assert torch.isfinite(MinPWarper()(logits)).any(dim=-1).all()


def test_top_k_keeps_ties_and_caps_k_to_vocabulary():
    logits = torch.tensor([[0.0, 2.0, 1.0, 2.0]])
    assert torch.isfinite(TopKWarper(1)(logits)).tolist() == [
        [False, True, False, True]
    ]
    torch.testing.assert_close(TopKWarper(20)(logits), logits)


@pytest.mark.parametrize(
    "factory",
    [
        TemperatureWarper,
        lambda: TopKWarper(None),
        lambda: TopPWarper(1),
        lambda: MinPWarper(0),
    ],
)
def test_disabled_warpers_preserve_logits(factory):
    warper = factory()
    logits = torch.tensor([[1.0, -2.0, 0.0]])
    torch.testing.assert_close(warper(logits), logits)
    # Wide, sharp distributions can accumulate to slightly more than one in
    # FP32. Disabled filtering must preserve even the low-probability candidates.
    logits = 4 * torch.randn((8, 4096), generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(warper(logits), logits, rtol=0, atol=0)


def test_temperature_changes_probability_ratio():
    logits = torch.tensor([[0.0, 2.0]])
    odds = TemperatureWarper(2)(logits).softmax(-1)
    assert float(odds[0, 1] / odds[0, 0]) == pytest.approx(2.7182818)


def test_repetition_penalty_is_sign_aware_windowed_and_batch_local():
    logits = torch.tensor([[4.0, -4.0, 2.0, 1.0], [4.0, -4.0, 2.0, 1.0]])
    tokens = torch.tensor([[0, 1, 1], [1, 2, 2]])
    result = RepetitionPenaltyProcessor(2, window=2)(logits, tokens)
    torch.testing.assert_close(
        result, torch.tensor([[4.0, -8.0, 2.0, 1.0], [4.0, -4.0, 1.0, 1.0]])
    )
    torch.testing.assert_close(
        logits, torch.tensor([[4.0, -4.0, 2.0, 1.0], [4.0, -4.0, 2.0, 1.0]])
    )
    fractional = torch.tensor([[0.5, -0.5, 2.0, 3.0]])
    history = torch.tensor([[3, 0, 1]])
    torch.testing.assert_close(
        RepetitionPenaltyProcessor(2, window=2)(fractional, history),
        torch.tensor([[0.25, -1.0, 2.0, 3.0]]),
    )
    torch.testing.assert_close(
        RepetitionPenaltyProcessor(0.5, window=1)(fractional, history),
        torch.tensor([[0.5, -0.25, 2.0, 3.0]]),
    )
    torch.testing.assert_close(
        RepetitionPenaltyProcessor()(fractional, history),
        torch.tensor([[0.5 / 1.1, -0.55, 2.0, 3.0 / 1.1]]),
    )


def test_frequency_and_presence_penalties_have_distinct_count_semantics():
    logits = torch.zeros(2, 4)
    tokens = torch.tensor([[1, 1, 2], [0, 3, 3]])
    torch.testing.assert_close(
        FrequencyPenaltyProcessor(0.5)(logits, tokens),
        torch.tensor([[0.0, -1.0, -0.5, 0.0], [-0.5, 0.0, 0.0, -1.0]]),
    )
    torch.testing.assert_close(
        PresencePenaltyProcessor(0.5)(logits, tokens),
        torch.tensor([[0.0, -0.5, -0.5, 0.0], [-0.5, 0.0, 0.0, -0.5]]),
    )
    counts = torch.tensor([[0.0, 2.0, 1.0, 0.0], [1.0, 0.0, 0.0, 2.0]])
    for component, expected in [
        (FrequencyPenaltyProcessor, counts),
        (PresencePenaltyProcessor, counts.clamp(max=1)),
    ]:
        torch.testing.assert_close(component(1)(logits, tokens), -expected)
        torch.testing.assert_close(component()(logits, tokens), -0.1 * expected)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RepetitionPenaltyProcessor(1),
        lambda: FrequencyPenaltyProcessor(0),
        lambda: PresencePenaltyProcessor(0),
    ],
)
def test_disabled_processors_preserve_logits(factory):
    processor = factory()
    logits = torch.tensor([[1.0, -2.0, 0.0]])
    torch.testing.assert_close(processor(logits, torch.tensor([[1, 1]])), logits)


def test_processing_precedes_filtering_when_selecting_next_token(monkeypatch):
    # Penalizing token 0 makes token 1 the top candidate before top-k is applied.
    result = sample_next_token(
        torch.tensor([[4.0, 3.0, 0.0]]),
        torch.tensor([[0]]),
        processors=[RepetitionPenaltyProcessor(2)],
        warpers=[TopKWarper(1)],
        sampler=GreedySampler(),
    )
    assert result.tolist() == [[1]]
    assert GreedySampler()(
        torch.tensor([[1.0, 5.0, 2.0], [8.0, 1.0, 2.0]])
    ).tolist() == [[1], [0]]
    sample = Mock(return_value=torch.tensor([[2]]))
    monkeypatch.setattr(torch, "multinomial", sample)
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    assert sample_next_token(logits, torch.tensor([[0]])).tolist() == [[2]]
    torch.testing.assert_close(sample.call_args.args[0], logits.softmax(-1))


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 0},
        {"top_k": 0},
        {"top_p": 0},
        {"top_p": 1.1},
        {"min_p": -0.1},
        {"min_p": 1.1},
        {"repetition_penalty": 0},
        {"repetition_window": 0},
    ],
)
def test_invalid_generation_options_fail_before_sampling(options):
    field, value = next(iter(options.items()))
    with pytest.raises(ValueError, match=field):
        GenerationConfig(**options)
    # Public components also reject invalid direct construction, independently
    # of GenerationConfig; this catches bypassing the high-level entry point.
    construct = {
        "temperature": TemperatureWarper,
        "top_k": TopKWarper,
        "top_p": TopPWarper,
        "min_p": MinPWarper,
        "repetition_penalty": RepetitionPenaltyProcessor,
        "repetition_window": lambda window: RepetitionPenaltyProcessor(window=window),
    }
    with pytest.raises(ValueError):
        construct[field](value)


@pytest.mark.parametrize(
    "field,component",
    [
        ("temperature", TemperatureWarper),
        ("top_p", TopPWarper),
        ("min_p", MinPWarper),
        ("repetition_penalty", RepetitionPenaltyProcessor),
        ("frequency_penalty", FrequencyPenaltyProcessor),
        ("presence_penalty", PresencePenaltyProcessor),
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True])
def test_generation_float_controls_reject_nonfinite_values(field, component, value):
    with pytest.raises(ValueError, match=field):
        GenerationConfig(**{field: value})
    with pytest.raises(ValueError):
        component(value)


@pytest.mark.parametrize("field", ["top_k", "repetition_window"])
@pytest.mark.parametrize("value", [True, 1.5, float("nan"), float("inf")])
def test_integer_generation_controls_reject_nonintegers(field, value):
    with pytest.raises(ValueError, match=field):
        GenerationConfig(**{field: value})

    component = (
        TopKWarper
        if field == "top_k"
        else lambda window: RepetitionPenaltyProcessor(window=window)
    )
    with pytest.raises(ValueError):
        component(value)


@pytest.mark.parametrize(
    "field",
    ["temperature", "repetition_penalty", "frequency_penalty", "presence_penalty"],
)
def test_required_generation_float_controls_reject_none(field):
    with pytest.raises(ValueError, match=field):
        GenerationConfig(**{field: None})  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_generation_sampling_requires_boolean(value):
    with pytest.raises(ValueError, match="sampling"):
        GenerationConfig(sampling=value)


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_eos_stops_generation_and_preserves_mode(use_cache, training):
    model = DecoderLab(
        GPTConfig(vocab_size=8, block_size=4, n_embd=8, n_head=2, n_layer=1)
    )
    model.train(training)
    for p in model.parameters():
        p.data.zero_()
    prompt = torch.tensor([[1, 2], [3, 4]])
    result = model.generate(
        prompt, 8, GenerationConfig(sampling=False), eos_token_id=0, use_cache=use_cache
    )
    assert result.tolist() == [[1, 2, 0], [3, 4, 0]]
    assert model.training is training


def test_generation_restores_training_mode_after_forward_error():
    model = DecoderLab(
        GPTConfig(vocab_size=8, block_size=4, n_embd=8, n_head=2, n_layer=1)
    )

    def fail(_module, _args):
        raise RuntimeError("forward failed")

    hook = model.register_forward_pre_hook(fail)
    try:
        prompt = torch.tensor([[1]])
        rng = torch.get_rng_state().clone()
        for invalid in (torch.tensor([1]), torch.empty((1, 0), dtype=torch.long)):
            with pytest.raises(ValueError, match="idx must have shape"):
                model.generate(invalid, 2)
        with pytest.raises(ValueError, match="max_new_tokens"):
            model.generate(prompt, -1)
        assert model.generate(prompt, 0) is prompt
        assert torch.equal(torch.get_rng_state(), rng)
        assert model.training
        with pytest.raises(RuntimeError, match="forward failed"):
            model.generate(torch.tensor([[1]]), 2)
        assert model.training
    finally:
        hook.remove()


@pytest.mark.parametrize("use_cache", [False, True])
def test_finished_batch_rows_stay_at_eos_until_all_rows_finish(monkeypatch, use_cache):
    import decoderlab.model as module

    samples = iter((torch.tensor([[0], [1]]), torch.tensor([[3], [0]])))
    monkeypatch.setattr(module, "sample_next_token", lambda **kwargs: next(samples))
    model = DecoderLab(
        GPTConfig(vocab_size=8, block_size=4, n_embd=8, n_head=2, n_layer=1)
    )
    result = model.generate(
        torch.tensor([[1], [2]]), 8, eos_token_id=0, use_cache=use_cache
    )
    assert result.tolist() == [[1, 0, 0], [2, 1, 0]]


def test_final_model_parameter_count_without_allocating_weights():
    with torch.device("meta"):
        model = DecoderLab(
            GPTConfig(
                vocab_size=50257, block_size=1024, n_embd=768, n_head=12, n_layer=12
            )
        )
    assert model.num_parameters() == 123551232
    assert model.lm_head.weight is model.token_embedding.weight


def test_rope_preserves_vector_norm_and_zero_position():
    with pytest.raises(ValueError, match="even head dimension"):
        RoPE(3, 8)
    rope = RoPE(4, 1024)
    # At position 1, the two frequencies for dimension 4 are 1 and 1/sqrt(10000).
    torch.testing.assert_close(rope.sin[1], torch.tensor([1.0, 0.01]).sin())
    # An independent long-position angle distinguishes base 10,000 from nearby
    # values that are indistinguishable under ordinary short-position tolerances.
    torch.testing.assert_close(
        rope.sin[1023, 1], torch.tensor(math.sin(1023 / 100)), rtol=1e-6, atol=1e-6
    )
    x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]]])
    cos, sin = rope(2)
    result = RoPE.apply_rotary(x, cos, sin)
    torch.testing.assert_close(result[..., 0, :], x[..., 0, :])
    torch.testing.assert_close(result.square().sum(-1), x.square().sum(-1))

    # Frequency construction must retain FP32 precision independently of the
    # caller's global default. This is separate from AMP autocast.
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        reference = RoPE(64, 1024)
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            torch.set_default_dtype(dtype)
            actual = RoPE(64, 1024)
            assert actual.cos.dtype == actual.sin.dtype == torch.float32
            torch.testing.assert_close(actual.cos, reference.cos, rtol=0, atol=0)
            torch.testing.assert_close(actual.sin, reference.sin, rtol=0, atol=0)
    finally:
        torch.set_default_dtype(previous_dtype)


def test_min_p_keeps_exactly_tied_maxima_at_threshold_one():
    logits = torch.tensor([[0.0, 0.0, -1.0]])
    assert torch.isfinite(MinPWarper(1)(logits)).tolist() == [[True, True, False]]


def test_generation_wrapper_new_controls_and_legacy_defaults(monkeypatch):
    import decoderlab.generation.service as module

    model = Mock()
    model.to.return_value = model
    model.device = "cpu"
    model.num_parameters.return_value = 32
    model.generate.side_effect = lambda idx, **kwargs: idx
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2]
    tokenizer.decode.return_value = "hello"
    monkeypatch.setattr(
        module,
        "load_best_model",
        lambda *a: (
            GPTConfig(vocab_size=32),
            TrainConfig(),
            tokenizer,
            {"model": {}, "step": 1},
        ),
    )
    monkeypatch.setattr(module, "DecoderLab", Mock(return_value=model))
    module.generate("ckpt", "hello", 2)
    default = model.generate.call_args.kwargs["config"]
    assert (default.sampling, default.frequency_penalty, default.presence_penalty) == (
        True,
        0,
        0,
    )
    module.generate(
        "ckpt",
        "hello",
        2,
        sampling=False,
        frequency_penalty=0.4,
        presence_penalty=-0.2,
        precision="fp32",
    )
    selected = model.generate.call_args.kwargs["config"]
    assert (
        selected.sampling,
        selected.frequency_penalty,
        selected.presence_penalty,
    ) == (False, 0.4, -0.2)


def test_generation_validates_config_device_and_precision_before_loading(
    monkeypatch,
):
    import decoderlab.generation.service as module

    load_best_model = Mock()
    monkeypatch.setattr(module, "load_best_model", load_best_model)

    with pytest.raises(ValueError, match="sampling"):
        module.generate(
            "ckpt",
            "hello",
            2,
            sampling="false",  # pyright: ignore[reportArgumentType]
        )
    load_best_model.assert_not_called()

    with pytest.raises(ValueError, match="Unknown device"):
        module.generate("ckpt", "hello", 2, device="invalid")
    load_best_model.assert_not_called()

    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        module.generate("ckpt", "hello", 2, device="cuda")
    load_best_model.assert_not_called()

    with pytest.raises(ValueError, match="Unknown precision"):
        module.generate("ckpt", "hello", 2, precision="invalid")
    load_best_model.assert_not_called()


@pytest.mark.parametrize("field", ["frequency_penalty", "presence_penalty"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True])
def test_generation_penalties_reject_nonfinite_or_boolean(field, value):
    from decoderlab.generation import GenerationConfig

    with pytest.raises(ValueError, match=field):
        GenerationConfig(**{field: value})
