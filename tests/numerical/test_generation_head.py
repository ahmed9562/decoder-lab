"""Generation projects only the final hidden state; scoring retains every position."""

import pytest
import torch

from decoderlab.config import GPTConfig
from decoderlab.generation import GenerationConfig
from decoderlab.model import DecoderLab


@pytest.fixture
def model():
    torch.manual_seed(42)
    return DecoderLab(GPTConfig(37, 16, 24, 3, 2, 0.0)).double().eval()


@pytest.mark.parametrize("cache", [False, True])
def test_last_position_matches_full_projection_and_cache(model, cache):
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    with torch.inference_mode():
        full = model(idx, use_cache=cache)
        reduced = model(idx, use_cache=cache, last_token_only=True)
    assert full[0].shape == (2, 3, 37)
    assert reduced[0].shape == (2, 1, 37)
    torch.testing.assert_close(full[0][:, -1:, :], reduced[0], atol=1e-11, rtol=1e-10)
    if cache:
        for full_pair, reduced_pair in zip(full[2], reduced[2], strict=True):
            for a, b in zip(full_pair, reduced_pair, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_targets_keep_full_loss_and_reject_truncation(model):
    idx = torch.tensor([[1, 2, 3]])
    targets = torch.tensor([[2, 3, 4]])
    model.train()
    logits, loss = model(idx, targets)
    expected = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 37), targets.reshape(-1)
    )
    assert logits.shape == (1, 3, 37)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.token_embedding.weight.grad is not None
    with pytest.raises(ValueError, match="last_token_only"):
        model(idx, targets, last_token_only=True)
    _, hidden_loss = model(idx, targets, return_logits=False)
    torch.testing.assert_close(hidden_loss, expected)


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("length", [3, 14, 18])
def test_every_generation_projection_has_one_position(model, cache, length):
    shapes = []
    handle = model.lm_head.register_forward_pre_hook(
        lambda module, args: shapes.append(args[0].shape)
    )
    idx = torch.arange(length).reshape(1, -1).remainder(37)
    try:
        result = model.generate(
            idx, 5, config=GenerationConfig(sampling=False), use_cache=cache
        )
    finally:
        handle.remove()
    assert result.size(1) == length + 5
    assert len(shapes) == 5
    assert all(shape[1] == 1 for shape in shapes)


def test_eval_default_remains_all_positions(model):
    # eval() is also used for likelihood scoring, not just generation.
    with torch.inference_mode():
        assert model(torch.tensor([[1, 2, 3]]))[0].shape == (1, 3, 37)


@pytest.mark.parametrize("prompt_length", [1, 7, 8, 12])
def test_cached_uncached_greedy_equivalence_across_window_boundary(prompt_length):
    from decoderlab.generation import GenerationConfig

    torch.manual_seed(40)
    model = DecoderLab(
        GPTConfig(vocab_size=16, block_size=8, n_embd=16, n_head=2, n_layer=2)
    ).eval()
    prompt = torch.arange(prompt_length).reshape(1, -1) % 16
    config = GenerationConfig(sampling=False)
    a = model.generate(prompt, 11, config=config, use_cache=True)
    b = model.generate(prompt, 11, config=config, use_cache=False)
    assert torch.equal(a, b)


def test_cached_forward_logits_and_context_limit():
    model = DecoderLab(
        GPTConfig(vocab_size=16, block_size=8, n_embd=16, n_head=2, n_layer=2)
    ).eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    logits, _, cache = model(tokens[:, :3], use_cache=True)
    original_cache = [(k.clone(), v.clone()) for k, v in cache]
    with pytest.raises(ValueError, match="one new token per call"):
        model(tokens[:, 3:5], past_key_values=cache, use_cache=True)
    for (old_k, old_v), (saved_k, saved_v) in zip(cache, original_cache, strict=True):
        assert old_k.size(-2) == old_v.size(-2) == 3
        torch.testing.assert_close(old_k, saved_k)
        torch.testing.assert_close(old_v, saved_v)
    for index in range(3, 8):
        logits, _, cache = model(
            tokens[:, index : index + 1], past_key_values=cache, use_cache=True
        )
        full, _ = model(tokens[:, : index + 1])
        assert torch.allclose(logits[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(tokens[:, :1], past_key_values=cache, use_cache=True)
