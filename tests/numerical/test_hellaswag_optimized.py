"""Independent full-logit references for selected-position benchmark scoring."""

import pytest
import torch

from decoderlab.config import (
    GPTConfig,
    HellaSwagConfig,
)
from decoderlab.evaluation.hellaswag import Example, HellaSwagEvaluator, score_examples
from decoderlab.model import DecoderLab


@pytest.fixture
def tiny():
    torch.manual_seed(42)
    return DecoderLab(GPTConfig(19, 16, 12, 3, 1, 0.0)).eval()


@pytest.fixture
def examples():
    return [
        Example(
            tuple(i % 19 for i in range(c)),
            tuple(
                tuple((i + j + 1) % 19 for i in range(n)) for j, n in enumerate(lengths)
            ),
            tuple(n * 2 for n in lengths),
            1,
        )
        for c, lengths in [(3, (1, 3, 5, 19)), (15, (1, 2, 4, 7)), (18, (1, 2, 8, 22))]
    ]


def reference(model, examples):
    result = []
    with torch.inference_mode():
        for e in examples:
            scores = []
            for ending in e.endings:
                tokens = e.context + ending
                score = 0.0
                for target in range(len(e.context), len(tokens)):
                    inputs = torch.tensor(
                        [tokens[max(0, target - model.block_size) : target]]
                    )
                    logits, _ = model(inputs)
                    score += logits[0, -1].log_softmax(-1)[tokens[target]].item()
                scores.append(score)
            result.append(scores)
    return torch.tensor(result, dtype=torch.float64)


@pytest.mark.parametrize(
    "batching", ["per_example", "cross_example", "length_bucketed"]
)
@pytest.mark.parametrize("batch", [1, 4, 7, 16])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_scores_match_independent_sliding_full_logits(
    tiny, examples, batching, batch, device
):
    expected = reference(tiny, examples)
    tiny.to(device)
    projected = []
    hook = tiny.lm_head.register_forward_pre_hook(
        lambda module, args: projected.append(args[0].ndim)
    )
    try:
        observed = score_examples(tiny, examples, 16, batch, device, batching=batching)
    finally:
        hook.remove()
    assert projected and set(projected) == {2}
    torch.testing.assert_close(
        torch.tensor(observed, dtype=torch.float64), expected, atol=1e-4, rtol=0
    )
    assert torch.tensor(observed).argmax(-1).tolist() == expected.argmax(-1).tolist()


def test_scoring_preserves_accumulator_and_selected_index_placement(monkeypatch):
    """Real meta operations verify placement, not CUDA kernels or score values."""
    from decoderlab.evaluation import hellaswag

    class ReachedFinalCheck(Exception):
        pass

    class MetadataModel:
        supports_logits_positions = True

        def __call__(self, inputs, *, logits_positions):
            rows, positions = logits_positions
            assert (
                inputs.device.type
                == rows.device.type
                == positions.device.type
                == "meta"
            )
            return torch.empty((rows.numel(), 7), device="meta"), None

    zeros = torch.zeros
    cross_entropy = hellaswag.F.cross_entropy

    def allocate(*args, **kwargs):
        value = zeros(*args, **kwargs)
        if value.dtype == torch.float64:
            assert value.device.type == "meta"
        return value

    def loss(logits, targets, **kwargs):
        assert logits.device.type == targets.device.type == "meta"
        return cross_entropy(logits, targets, **kwargs)

    def final_check(scores):
        assert scores.device.type == "meta"
        raise ReachedFinalCheck

    monkeypatch.setattr(torch, "zeros", allocate)
    monkeypatch.setattr(hellaswag.F, "cross_entropy", loss)
    monkeypatch.setattr(torch, "isfinite", final_check)
    jobs = [hellaswag.Job(0, 0, (1, 2), (0,), (2,))]
    with pytest.raises(ReachedFinalCheck):
        hellaswag._score_jobs(MetadataModel(), jobs, 1, 1, "meta")


def test_selection_precedes_head_and_default_training_gradients_unchanged(tiny):
    inputs = torch.tensor([[1, 2, 3], [4, 5, 6]])
    rows = torch.tensor([0, 1, 0])
    positions = torch.tensor([2, 0, 1])
    expected, _ = tiny(inputs)
    shapes = []
    hook = tiny.lm_head.register_forward_pre_hook(
        lambda module, args: shapes.append(args[0].shape)
    )
    selected, _ = tiny(inputs, logits_positions=(rows, positions))
    hook.remove()
    assert shapes == [torch.Size([3, 12])]
    torch.testing.assert_close(selected, expected[rows, positions])
    selected.sum().backward()
    selected_grads = {n: p.grad.clone() for n, p in tiny.named_parameters()}
    tiny.zero_grad(set_to_none=True)
    full, _ = tiny(inputs)
    full[rows, positions].sum().backward()
    for n, p in tiny.named_parameters():
        torch.testing.assert_close(p.grad, selected_grads[n], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("option", ["targets", "last_token_only", "use_cache"])
def test_selection_rejects_conflicting_forward_modes(tiny, option):
    inputs = torch.tensor([[1, 2]])
    kwargs = {option: inputs if option == "targets" else True}
    with pytest.raises(ValueError, match="logits_positions"):
        tiny(inputs, logits_positions=(torch.tensor([0]), torch.tensor([0])), **kwargs)


def test_selection_validates_index_geometry(tiny, monkeypatch):
    with pytest.raises(ValueError, match="index tensors"):
        tiny(
            torch.tensor([[1, 2]]),
            logits_positions=(torch.tensor([[0]]), torch.tensor([1])),
        )
    for rows, positions in [
        (torch.tensor([0]), torch.tensor([[1]])),
        (torch.tensor([0, 0]), torch.tensor([1])),
        (torch.tensor([0], dtype=torch.int32), torch.tensor([1])),
        (torch.tensor([0]), torch.tensor([1], dtype=torch.int32)),
    ]:
        with pytest.raises(ValueError, match="index tensors"):
            tiny(torch.tensor([[1, 2]]), logits_positions=(rows, positions))

    # Meta indices exercise independent device predicates without a GPU. Invalid
    # selections must be rejected before embedding or unsafe indexing executes.
    from unittest.mock import Mock

    embedding = Mock(side_effect=AssertionError("Invalid indices reached embedding"))
    monkeypatch.setattr(tiny.token_embedding, "forward", embedding)
    for row_device, position_device in (
        ("meta", "cpu"),
        ("cpu", "meta"),
        ("meta", "meta"),
    ):
        rows = torch.zeros(1, dtype=torch.long, device=row_device)
        positions = torch.zeros(1, dtype=torch.long, device=position_device)
        with pytest.raises(ValueError, match="index tensors"):
            tiny(torch.tensor([[1, 2]]), logits_positions=(rows, positions))
    embedding.assert_not_called()


def test_empty_rank_still_reduces_and_restores_model_mode(
    tiny, examples, tmp_path, monkeypatch
):
    from decoderlab.evaluation import hellaswag

    evaluator = object.__new__(HellaSwagEvaluator)
    evaluator.config = HellaSwagConfig(
        enabled=True, path="unused", batching="length_bucketed"
    )
    evaluator.block_size = 16
    evaluator.examples = examples[:1]

    def reduce(value):
        assert value.tolist() == [0.0, 0.0, 0.0]
        return torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)

    monkeypatch.setattr(hellaswag, "all_reduce_sum", reduce)
    tiny.train()
    assert evaluator.evaluate(tiny, "cpu", rank=1, world_size=2) == {
        "accuracy": 1.0,
        "accuracy_norm": 1.0,
        "examples": 1,
    }
    assert tiny.training
