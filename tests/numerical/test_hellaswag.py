import json
import math

import pytest
import torch

from decoderlab.config import (
    GPTConfig,
    HellaSwagConfig,
    TrainConfig,
)
from decoderlab.evaluation.hellaswag import (
    Example,
    HellaSwagEvaluator,
    clean_text,
    encode_example,
    score_choices,
)
from decoderlab.training.factory import build_hellaswag
from tests.helpers import non_utf8_default_reads


class TinyTokenizer:
    def encode(self, text):
        return [ord(character) % 5 for character in text]


class ConstantLM(torch.nn.Module):
    def forward(self, tokens):
        probabilities = torch.tensor([0.02, 0.5, 0.4, 0.04, 0.04], device=tokens.device)
        return probabilities.log().expand(*tokens.shape, 5), None


class PrefixLM(torch.nn.Module):
    def forward(self, tokens):
        # Causal logits depend on the visible window, exposing off-by-one errors.
        center = tokens.cumsum(dim=1) % 5
        logits = (
            -(torch.arange(5, device=tokens.device) - center[..., None]).abs().float()
        )
        return logits, None


def record(label: int | str = 0):
    return {
        "activity_label": "Test",
        "ctx_a": "A person moves.",
        "ctx_b": "then",
        "label": label,
        "endings": ["one step", "two steps", "three steps", "four steps"],
    }


def dataset(tmp_path, records=None):
    path = tmp_path / "hellaswag.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in (records or [record()])), encoding="utf-8"
    )
    return str(path)


def test_short_scoring_is_ending_only():
    example = Example((0, 0, 0), ((1, 1), (2,), (3, 3, 3), (4, 4)), (4, 1, 3, 2), 0)
    scores = score_choices(ConstantLM(), example, 16, 4, "cpu")
    expected = [
        2 * math.log(0.5),
        math.log(0.4),
        3 * math.log(0.04),
        2 * math.log(0.04),
    ]
    assert scores == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(
    "context_length,ending_length,block_size",
    [(2, 3, 8), (2, 10, 4), (12, 7, 4), (4, 5, 4), (1, 3, 1)],
)
def test_scoring_matches_token_by_token_sliding_reference(
    context_length, ending_length, block_size
):
    example = Example(
        tuple(i % 5 for i in range(context_length)),
        tuple(tuple((i + j) % 5 for i in range(ending_length + j)) for j in range(4)),
        (1, 2, 3, 4),
        0,
    )
    model = PrefixLM()
    expected = []
    for ending in example.endings:
        sequence = example.context + ending
        score = 0.0
        for target in range(len(example.context), len(sequence)):
            window = torch.tensor([sequence[max(0, target - block_size) : target]])
            logits, _ = model(window)
            score += logits[0, -1].log_softmax(-1)[sequence[target]].item()
        expected.append(score)
    assert score_choices(model, example, block_size, 1, "cpu") == pytest.approx(
        expected, abs=1e-5
    )
    assert score_choices(model, example, block_size, 4, "cpu") == pytest.approx(
        expected, abs=1e-5
    )


def test_raw_and_character_normalized_accuracy_are_distinct(tmp_path):
    evaluator = HellaSwagEvaluator(
        HellaSwagConfig(enabled=True, path=dataset(tmp_path)), TinyTokenizer(), 8
    )
    evaluator.examples = [
        Example((0,), ((1, 1), (2,), (3, 3, 3), (4, 4)), (4, 1, 3, 2), 0)
    ]
    model = ConstantLM()
    rng = torch.get_rng_state().clone()
    scores = evaluator.evaluate(model, "cpu")
    assert scores == {"accuracy": 0.0, "accuracy_norm": 1.0, "examples": 1}
    assert model.training
    assert torch.equal(torch.get_rng_state(), rng)
    model.eval()
    assert evaluator.evaluate(model, "cpu") == scores
    assert not model.training


def test_restores_model_mode_after_error(tmp_path):
    class BrokenLM(torch.nn.Module):
        def forward(self, tokens):
            raise RuntimeError("intentional")

    evaluator = HellaSwagEvaluator(
        HellaSwagConfig(enabled=True, path=dataset(tmp_path)), TinyTokenizer(), 4
    )
    model = BrokenLM()
    with pytest.raises(RuntimeError, match="intentional"):
        evaluator.evaluate(model, "cpu")
    assert model.training


def test_limit_and_zero_for_full_file(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    path = dataset(tmp_path, [dict(record(i % 4), ctx_a="Ё moves.") for i in range(5)])
    source = Path(path)
    records = [
        json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
    ]
    source.write_text(
        "\n"
        + "\n\n".join(json.dumps(row, ensure_ascii=False) for row in records)
        + "\n",
        encoding="utf-8",
    )
    real_open = Path.open
    reads = []

    class Reader:
        def __enter__(self):
            self.stream = real_open(source, "rb")
            self.eof = False
            return self

        def read(self, size):
            assert not self.eof, "Dataset hashing must terminate at EOF"
            assert isinstance(size, int) and size > 0
            reads.append(size)
            chunk = self.stream.read(size)
            self.eof = chunk == b""
            return chunk

        def __exit__(self, *args):
            self.stream.close()

    def open_file(target, mode="r", *args, **kwargs):
        return (
            Reader()
            if target == source and mode == "rb"
            else real_open(target, mode, *args, **kwargs)
        )

    monkeypatch.setattr(Path, "open", open_file)
    with non_utf8_default_reads(monkeypatch, source):
        limited = HellaSwagEvaluator(
            HellaSwagConfig(enabled=True, path=path, max_examples=2), TinyTokenizer(), 8
        )
        complete = HellaSwagEvaluator(
            HellaSwagConfig(enabled=True, path=path, max_examples=0), TinyTokenizer(), 8
        )
    assert len(limited.examples) == 2
    assert len(complete.examples) == 5
    assert [example.label for example in complete.examples] == [0, 1, 2, 3, 0]
    assert complete.examples[0].context == tuple(
        ord(c) % 5 for c in "Test: Ё moves. Then"
    )
    with real_open(source, "rb") as stream:
        expected = hashlib.sha256(stream.read()).hexdigest()
    assert limited.dataset_sha256 == complete.dataset_sha256 == expected
    assert len(reads) >= 4


@pytest.mark.parametrize(
    "bad",
    [
        {"label": -1},
        {"label": ""},
        {"label": True},
        {"label": 4},
        {"label": "4"},
        {"label": "01"},
        {"endings": ["one"]},
        {"endings": ["", "b", "c", "d"]},
        {"ctx_a": None},
    ],
)
def test_invalid_examples_fail_with_line_number(tmp_path, bad):
    row = record()
    row.update(bad)
    with pytest.raises(ValueError, match=":1:"):
        HellaSwagEvaluator(
            HellaSwagConfig(enabled=True, path=dataset(tmp_path, [row])),
            TinyTokenizer(),
            8,
        )


def test_missing_and_empty_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="download|Download"):
        HellaSwagEvaluator(
            HellaSwagConfig(enabled=True, path=str(tmp_path / "missing")),
            TinyTokenizer(),
            8,
        )
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="no examples"):
        HellaSwagEvaluator(
            HellaSwagConfig(enabled=True, path=str(empty)), TinyTokenizer(), 8
        )


def test_disabled_never_reads_data():
    config = TrainConfig(hellaswag=HellaSwagConfig(enabled=False, path="missing.jsonl"))
    assert build_hellaswag(config, TinyTokenizer(), 8) is None


def test_prompt_cleanup_and_label_string():
    assert clean_text(" How [title] [noise] works  today ") == "How.  works today"
    assert encode_example(record("2"), TinyTokenizer()).label == 2
    for label in ("0", "3"):
        assert encode_example(record(label), TinyTokenizer()).label == int(label)
    texts = []

    class RecordingTokenizer:
        def encode(self, text):
            texts.append(text)
            return [1]

    encode_example(record(), RecordingTokenizer())
    assert texts == [
        "Test: A person moves. Then",
        " one step",
        " two steps",
        " three steps",
        " four steps",
    ]
    for empty_call in (0, 1):

        class EmptyTokenizer:
            call = 0

            def encode(self, text, empty_call=empty_call):
                index = self.call
                self.call += 1
                return [] if index == empty_call else [1]

        with pytest.raises(ValueError, match="Tokenizer produced"):
            encode_example(record(), EmptyTokenizer())


def test_distributed_example_partition_counts_each_example_once(tmp_path, monkeypatch):
    import decoderlab.evaluation.hellaswag as module

    evaluator = HellaSwagEvaluator(
        HellaSwagConfig(
            enabled=True, path=dataset(tmp_path, [record(i % 4) for i in range(5)])
        ),
        TinyTokenizer(),
        8,
    )
    totals = []
    monkeypatch.setattr(
        module, "all_reduce_sum", lambda value: totals.append(value.clone()) or value
    )
    evaluator.evaluate(ConstantLM(), "cpu", rank=0, world_size=2)
    evaluator.evaluate(ConstantLM(), "cpu", rank=1, world_size=2)
    assert [int(total[2]) for total in totals] == [3, 2]
    single = evaluator.evaluate(ConstantLM(), "cpu")
    aggregate = totals[0] + totals[1]
    assert single["accuracy"] == aggregate[0].item() / 5
    assert single["accuracy_norm"] == aggregate[1].item() / 5


def test_nonfinite_scores_rejected(tmp_path):
    class InvalidLM(ConstantLM):
        def forward(self, tokens):
            logits, _ = super().forward(tokens)
            return logits * float("nan"), None

    evaluator = HellaSwagEvaluator(
        HellaSwagConfig(enabled=True, path=dataset(tmp_path)), TinyTokenizer(), 8
    )
    with pytest.raises(ValueError, match="Non-finite"):
        evaluator.evaluate(InvalidLM(), "cpu")


def test_hellaswag_only_skips_shards_and_loss_evaluation(tmp_path, monkeypatch):
    import decoderlab.evaluation.service as module
    from decoderlab.model import DecoderLab

    model_config = GPTConfig(vocab_size=5, block_size=16, n_embd=8, n_head=2, n_layer=1)
    model = DecoderLab(model_config)
    config = TrainConfig(tokens_path="missing-shards")
    monkeypatch.setattr(
        module,
        "load_best_model",
        lambda *args: (
            model_config,
            config,
            TinyTokenizer(),
            {"model": model.state_dict()},
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("HellaSwag-only must not load shards or estimate loss")

    monkeypatch.setattr(module, "build_datasets", forbidden)
    monkeypatch.setattr(module, "estimate_loss", forbidden)
    scores = module.evaluate_checkpoint(
        "checkpoint",
        device="cpu",
        hellaswag_only=True,
        hellaswag_path=dataset(tmp_path),
        hellaswag_batch_size=2,
    )
    assert scores["hellaswag_examples"] == 1
    assert scores and all(key.startswith("hellaswag_") for key in scores)
    config.hellaswag = HellaSwagConfig(enabled=False, path=dataset(tmp_path))
    assert (
        module.evaluate_checkpoint("checkpoint", device="cpu", hellaswag_only=True)[
            "hellaswag_examples"
        ]
        == 1
    )


def test_hellaswag_only_rejects_disabled_benchmark_before_loading():
    from decoderlab.evaluation.service import evaluate_checkpoint

    with pytest.raises(ValueError, match="conflicts"):
        evaluate_checkpoint("nonexistent", hellaswag_only=True, hellaswag=False)


def test_harness_pair_policy_exposes_boundary_tokenization_difference():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[2]
        / "reproduction/shared/hellaswag_reference_policy.py"
    )
    spec = importlib.util.spec_from_file_location("reference_policy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Tokenizer:
        def encode(self, text):
            return {"prompt": [1], " ending": [2], "prompt ending": [1, 3]}[text]

    context, ending = module.encode_pair(Tokenizer(), "prompt", " ending")
    assert context == (1,) and ending == (3,)
    assert tuple(Tokenizer().encode(" ending")) != ending


def test_fixed_window_and_sliding_agree_on_short_but_not_all_long_examples():
    import importlib.util
    from pathlib import Path

    from decoderlab.evaluation.hellaswag import Example, score_choices

    spec = importlib.util.spec_from_file_location(
        "reference_policy",
        Path(__file__).resolve().parents[2]
        / "reproduction/shared/hellaswag_reference_policy.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class HistoryModel(torch.nn.Module):
        def forward(self, tokens):
            center = tokens.cumsum(-1) % 5
            return -(torch.arange(5) - center[..., None]).abs().float(), None

    model = HistoryModel()
    for context, expect_equal in [((1, 2), True), ((1, 2, 3, 4, 1, 2, 3), False)]:
        ending = (2, 3, 4)
        example = Example(context, (ending,) * 4, (3,) * 4, 0)
        sliding = score_choices(model, example, 8, 4, "cpu")[0]
        fixed = module.score_fixed_window(model, context, ending, 8, "cpu")
        if expect_equal:
            assert sliding == pytest.approx(fixed, abs=1e-6)
        else:
            assert abs(sliding - fixed) > 1e-4
