from typing import cast

import pytest
import torch

from decoderlab.config import GPTConfig
from decoderlab.generation import GenerationConfig
from decoderlab.model import Block, DecoderLab


def make_model(**overrides) -> DecoderLab:
    defaults = {
        "vocab_size": 65,
        "block_size": 32,
        "n_embd": 16,
        "n_head": 4,
        "n_layer": 2,
        "dropout": 0.0,
    }
    defaults.update(overrides)
    return DecoderLab(GPTConfig(**defaults))


def test_forward_shapes(monkeypatch):
    # Check initialization dispatch independently of resulting model outputs.
    calls = []
    normal = torch.nn.init.normal_

    def initialize(tensor, mean=0.0, std=1.0, **kwargs):
        calls.append((tensor, mean, std))
        return normal(tensor, mean=mean, std=std, **kwargs)

    monkeypatch.setattr(torch.nn.init, "normal_", initialize)
    model = make_model()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            assert any(
                t is module.weight and mean == 0.0 and std == 0.02
                for t, mean, std in calls
            )
    idx = torch.randint(0, 65, (4, 32))
    logits, loss = model(idx)
    assert logits.shape == (4, 32, 65)
    assert loss is None


def test_forward_with_targets_computes_loss():
    model = make_model()
    idx = torch.randint(0, 65, (4, 32))
    targets = torch.randint(0, 65, (4, 32))
    logits, loss = model(idx, targets)
    assert loss is not None
    assert loss.ndim == 0
    assert loss.item() > 0
    expected = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten()
    )
    torch.testing.assert_close(loss, expected)


def test_generate_grows_sequence_and_respects_block_size():
    model = make_model()
    idx = torch.zeros((1, 1), dtype=torch.long)
    lengths = []
    hook = model.register_forward_pre_hook(
        lambda _model, args: lengths.append(args[0].shape[1])
    )
    try:
        out = model.generate(idx, max_new_tokens=50)
    finally:
        hook.remove()
    assert out.shape == (1, 51)
    assert torch.equal(out[:, : idx.size(1)], idx)
    assert max(lengths) == model.block_size
    assert all(0 < length <= model.block_size for length in lengths)


@pytest.mark.parametrize("use_cache", [False, True])
def test_generate_with_top_k(use_cache, monkeypatch):
    model = make_model()
    model.eval()

    idx = torch.tensor([[1, 2, 3]])

    out = model.generate(
        idx,
        max_new_tokens=5,
        config=GenerationConfig(top_k=5),
        use_cache=use_cache,
    )

    assert out.shape == (1, 8)
    assert torch.equal(out[:, :3], idx)
    # The first generated token must belong to the original context's top five.
    logits, _ = model(idx)
    allowed = logits[0, -1].topk(5).indices
    assert (out[0, 3] == allowed).any()

    import decoderlab.model as module
    from decoderlab.generation import GreedySampler
    from decoderlab.generation.processors import (
        FrequencyPenaltyProcessor,
        PresencePenaltyProcessor,
        RepetitionPenaltyProcessor,
    )
    from decoderlab.generation.warpers import (
        MinPWarper,
        TemperatureWarper,
        TopKWarper,
        TopPWarper,
    )

    original = module.sample_next_token
    calls = []

    def observe(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(module, "sample_next_token", observe)
    controlled = model.generate(
        idx,
        2,
        GenerationConfig(
            top_k=5,
            top_p=0.9,
            min_p=0.05,
            temperature=0.8,
            sampling=False,
            repetition_penalty=1.2,
            repetition_window=2,
            frequency_penalty=0.1,
            presence_penalty=0.2,
        ),
        use_cache=use_cache,
    )
    assert torch.equal(controlled[:, :3], idx)
    assert len(calls) == 2
    assert [type(p) for p in calls[0]["processors"]] == [
        RepetitionPenaltyProcessor,
        FrequencyPenaltyProcessor,
        PresencePenaltyProcessor,
    ]
    assert [type(w) for w in calls[0]["warpers"]] == [
        TemperatureWarper,
        TopKWarper,
        TopPWarper,
        MinPWarper,
    ]
    assert isinstance(calls[0]["sampler"], GreedySampler)
    repetition, frequency, presence = calls[0]["processors"]
    assert (
        repetition.penalty,
        repetition.window,
        frequency.penalty,
        presence.penalty,
    ) == (1.2, 2, 0.1, 0.2)
    temperature, top_k, top_p, min_p = calls[0]["warpers"]
    assert (temperature.temperature, top_k.top_k, top_p.top_p, min_p.min_p) == (
        0.8,
        5,
        0.9,
        0.05,
    )
    # Independent first-token oracle: repetition applies only to the last two
    # prompt tokens; frequency/presence apply to all prompt occurrences.
    expected = logits[0, -1].clone()
    selected = expected[idx[0, -2:]]
    expected[idx[0, -2:]] = torch.where(selected < 0, selected * 1.2, selected / 1.2)
    expected[idx[0]] -= 0.1 + 0.2
    assert controlled[0, 3].item() == expected.argmax().item()


def test_causality_earlier_positions_unaffected_by_later_tokens(monkeypatch):
    model = make_model()
    model.eval()
    idx = torch.randint(0, 65, (2, 10))
    idx_perturbed = idx.clone()
    idx_perturbed[:, -1] = (idx_perturbed[:, -1] + 1) % 65

    logits1, _ = model(idx)
    logits2, _ = model(idx_perturbed)

    assert torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-5)
    from torch.nn import functional

    attention = make_model(dropout=0.25)
    sdpa = functional.scaled_dot_product_attention
    observed = []

    def observe(*args, **kwargs):
        observed.append(kwargs["dropout_p"])
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(functional, "scaled_dot_product_attention", observe)
    attention.train()
    residual_dropout = cast(Block, attention.blocks[0]).att.resid_dropout
    assert isinstance(residual_dropout, torch.nn.Dropout)
    assert residual_dropout.p == 0.25
    attention(idx)
    assert observed == [0.25, 0.25]
    observed.clear()
    attention.eval()
    attention(idx)
    assert observed == [0.0, 0.0]


def test_num_parameters_matches_manual_count():
    model = make_model()
    manual = sum(p.numel() for p in model.parameters())
    assert model.num_parameters(trainable_only=False) == manual == 9312
    assert model.lm_head.weight is model.token_embedding.weight
    assert not {"rope.cos", "rope.sin"} & model.state_dict().keys()
    frozen = model.token_embedding.weight.numel()
    model.token_embedding.weight.requires_grad_(False)
    assert model.num_parameters() == manual - frozen
    assert model.num_parameters(trainable_only=True) == manual - frozen
    assert model.num_parameters(trainable_only=False) == manual
    # This shape distinguishes rounding by 64 from division by 65.
    wider = make_model(n_embd=122, n_head=1)
    feedforward = cast(Block, wider.blocks[0]).ffwd
    assert feedforward.gate_value.weight.shape == (768, 122)
    assert feedforward.out.weight.shape == (122, 384)


def test_rejects_sequence_longer_than_block_size():
    model = make_model(block_size=8)
    idx = torch.randint(0, 65, (1, 16))
    with pytest.raises(ValueError, match="exceeds"):
        model(idx)
    tokens = idx[:, :3]
    with pytest.raises(RuntimeError, match="evaluation/inference"):
        model(tokens, use_cache=True)
    model.eval()
    with pytest.raises(ValueError, match="Targets cannot"):
        model(tokens, targets=tokens, use_cache=True)
    _, _, cache = model(tokens, use_cache=True)
    with pytest.raises(ValueError, match="requires use_cache"):
        model(tokens, past_key_values=cache)
    with pytest.raises(ValueError, match="number of layer caches"):
        model(tokens, past_key_values=cache[:1], use_cache=True)
    inconsistent = (cache[0], (cache[1][0][..., :-1, :], cache[1][1][..., :-1, :]))
    with pytest.raises(ValueError, match="Inconsistent cache lengths"):
        model(tokens, past_key_values=inconsistent, use_cache=True)


def test_block_preserves_residual_when_sublayers_are_zero(monkeypatch):
    model = make_model()

    block = cast(Block, model.blocks[0])

    for parameter in block.att.parameters():
        parameter.data.zero_()

    for parameter in block.ffwd.parameters():
        parameter.data.zero_()

    x = torch.randn(2, 8, 16)

    cos, sin = model.rope(x.shape[1])

    out, cache = block(x, cos, sin)

    assert cache is None
    assert torch.allclose(out, x, atol=1e-6)
    # Nonzero independent sublayer outputs detect residual sign mistakes.
    for attention, feedforward in [(2.0, 0.0), (0.0, 3.0)]:
        monkeypatch.setattr(
            block.att,
            "forward",
            lambda value, *a, attention=attention, **kw: (
                torch.full_like(value, attention),
                None,
            ),
        )
        monkeypatch.setattr(
            block.ffwd,
            "forward",
            lambda value, feedforward=feedforward: torch.full_like(value, feedforward),
        )
        actual, _ = block(x, cos, sin)
        torch.testing.assert_close(actual, x + attention + feedforward)


def test_cached_and_uncached_greedy_generation_match_across_context_limit():
    model = make_model(block_size=8)
    model.eval()
    prompt = torch.tensor([[1, 2, 3]])
    config = GenerationConfig(sampling=False)
    cached = model.generate(prompt, max_new_tokens=12, config=config, use_cache=True)
    uncached = model.generate(prompt, max_new_tokens=12, config=config, use_cache=False)
    assert torch.equal(cached, uncached)
