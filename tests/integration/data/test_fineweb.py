from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from decoderlab.data.preparation import fineweb


def test_iter_fineweb_text_stops_before_document_exceeding_token_cap(monkeypatch):
    examples = [
        {"text": "first", "token_count": 3},
        {"text": "second", "token_count": 4},
        {"text": "third", "token_count": 1},
    ]

    class Dataset:
        def __iter__(self):
            return iter(examples)

    monkeypatch.setattr(
        fineweb,
        "iter_fineweb_records",
        lambda *args, **kwargs: Dataset(),
    )

    assert list(fineweb.iter_fineweb_text(max_tokens=6)) == ["first"]


def test_iter_fineweb_text_rejects_both_limits():
    with pytest.raises(ValueError, match="either max_documents or max_tokens"):
        list(
            fineweb.iter_fineweb_text(
                max_documents=10,
                max_tokens=100,
            )
        )


def test_iter_fineweb_text_requires_fineweb_token_count_for_token_cap(monkeypatch):
    class Dataset:
        def __iter__(self):
            return iter([{"text": "missing metadata"}])

    monkeypatch.setattr(
        fineweb,
        "iter_fineweb_records",
        lambda *args, **kwargs: Dataset(),
    )

    with pytest.raises(ValueError, match="token_count"):
        list(fineweb.iter_fineweb_text(max_tokens=100))


@pytest.mark.parametrize("count", [7, 0, -1, True, "7", None])
def test_document_count_accepts_only_positive_integer_metadata(monkeypatch, count):
    builder = SimpleNamespace(
        info=SimpleNamespace(splits={"train": SimpleNamespace(num_examples=count)})
    )
    monkeypatch.setattr(
        fineweb, "load_dataset_builder", lambda *args, **kwargs: builder
    )
    assert fineweb.get_dataset_document_count() == (7 if count == 7 else None)


def test_document_count_handles_unavailable_or_missing_split(monkeypatch):
    loader = Mock(side_effect=OSError("offline"))
    monkeypatch.setattr(fineweb, "load_dataset_builder", loader)
    assert fineweb.get_dataset_document_count() is None
    loader.side_effect = None
    loader.return_value = SimpleNamespace(info=SimpleNamespace(splits=None))
    assert fineweb.get_dataset_document_count() is None
    loader.return_value = SimpleNamespace(info=SimpleNamespace(splits={}))
    assert fineweb.get_dataset_document_count() is None


def test_document_limit_is_applied_to_stream_with_explicit_source(monkeypatch):
    consumed = []

    def records():
        for text in ("first", "second", "must not be requested"):
            consumed.append(text)
            yield {"text": text}

    loader = Mock(side_effect=lambda *a: records())
    monkeypatch.setattr(fineweb, "iter_fineweb_records", loader)
    assert list(fineweb.iter_fineweb_text("sample-10BT", "train", max_documents=2)) == [
        "first",
        "second",
    ]
    assert consumed == ["first", "second"]
    loader.assert_called_once_with("sample-10BT", "train")


@pytest.mark.parametrize("ending", ["token_cap", "error", "cancel", "exhausted"])
def test_stream_closes_source_before_collecting(monkeypatch, ending):
    events = []

    def records():
        try:
            yield {"text": "first", "token_count": 3}
            yield {"text": None if ending == "error" else "second", "token_count": 4}
        finally:
            events.append("closed")

    monkeypatch.setattr(fineweb, "iter_fineweb_records", lambda *a, **k: records())
    monkeypatch.setattr(fineweb.gc, "collect", lambda: events.append("collected"))
    stream = fineweb.iter_fineweb_text(max_tokens=3 if ending == "token_cap" else None)
    if ending == "cancel":
        assert next(stream) == "first"
        stream.close()
    elif ending == "error":
        with pytest.raises(TypeError):
            list(stream)
    else:
        assert list(stream) == (
            ["first"] if ending == "token_cap" else ["first", "second"]
        )
    assert events == ["closed", "collected"]


def test_fineweb_loader_disables_parquet_speculative_io(monkeypatch):
    import io

    fsspec = pytest.importorskip("fsspec")
    parquet = pytest.importorskip("pyarrow.parquet")
    source = io.BytesIO(b"fixture")
    reader = Mock()
    reader.schema_arrow.names = ["text", "token_count"]
    batch = Mock()
    batch.to_pylist.return_value = [{"text": "first", "token_count": 1}]
    reader.iter_batches.return_value = iter([batch])
    constructor = Mock(return_value=reader)
    monkeypatch.setattr(fsspec, "open", lambda *a, **k: source)
    monkeypatch.setattr(parquet, "ParquetFile", constructor)
    assert list(fineweb.iter_parquet_records(["local"])) == [
        {"text": "first", "token_count": 1}
    ]
    constructor.assert_called_once_with(source, pre_buffer=False)
    reader.iter_batches.assert_called_once_with(
        batch_size=64, columns=["text", "token_count"], use_threads=False
    )
    reader.close.assert_called_once_with(force=True)
    assert source.closed


@pytest.mark.parametrize(
    "datasets_version,arrow_version",
    [
        ("4.8.5", "23.0.1"),
        ("4.4.1", "23.0.1"),
        ("5.0.0", "25.0.1"),
        ("5.2.0", "26.0.1"),
        ("5.0.0", "20.0.0"),
        ("5.0.0", "24.0.1"),
    ],
)
def test_unsupported_parquet_backends_fail_before_streaming(
    datasets_version, arrow_version
):
    with pytest.raises(RuntimeError, match="supported online Parquet backend"):
        fineweb.validate_streaming_versions(datasets_version, arrow_version)


@pytest.mark.parametrize(
    "datasets_version,arrow_version", [("5.0.0", "23.0.1"), ("5.2.0", "24.0.0")]
)
def test_supported_parquet_backend_versions(datasets_version, arrow_version):
    fineweb.validate_streaming_versions(datasets_version, arrow_version)


@pytest.mark.parametrize("fails", [False, True])
def test_training_closes_underconsumed_source(monkeypatch, tmp_path, fails):
    import decoderlab.tokenizer.training as module

    events = []

    def source(**kwargs):
        try:
            yield "first"
            yield "second"
        finally:
            events.append("closed")

    def train(texts, **kwargs):
        assert next(texts) == "first"
        if fails:
            raise RuntimeError("trainer failure")
        return SimpleNamespace(vocab_size=32, save=lambda p: events.append("saved"))

    monkeypatch.setattr(module, "iter_fineweb_text", source)
    monkeypatch.setattr(module.FastBPETokenizer, "from_iterator", train)
    if fails:
        with pytest.raises(RuntimeError, match="trainer failure"):
            module.train_tokenizer(tmp_path / "tok.json", 32, "sample-10BT", 8, None)
    else:
        module.train_tokenizer(tmp_path / "tok.json", 32, "sample-10BT", 8, None)
    assert events == (["closed"] if fails else ["closed", "saved"])


@pytest.mark.parametrize("fails", [False, True])
def test_preparation_closes_source_on_encoded_cap_or_error(
    monkeypatch, tmp_path, fails
):
    import decoderlab.data.preparation.pipeline as module
    from decoderlab.tokenizer import FastBPETokenizer

    tokenizer = FastBPETokenizer.from_iterator(["a b"] * 8, 32)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    events = []

    def source(**kwargs):
        try:
            yield from ["a"] * 8
        finally:
            events.append("closed")

    monkeypatch.setattr(module, "iter_fineweb_text", source)
    monkeypatch.setattr(module, "get_dataset_document_count", lambda **k: None)
    if fails:
        monkeypatch.setattr(
            module.FastBPETokenizer,
            "encode_batch",
            Mock(side_effect=RuntimeError("encoding failure")),
        )
        with pytest.raises(RuntimeError, match="encoding failure"):
            module.prepare_data(
                path,
                tmp_path / "prepared",
                max_tokens=4,
                batch_size=1,
                validation_every=2,
            )
        assert not (tmp_path / "prepared").exists()
    else:
        module.prepare_data(
            path, tmp_path / "prepared", max_tokens=4, batch_size=1, validation_every=2
        )
        assert (tmp_path / "prepared/train/manifest.json").is_file()
        assert (tmp_path / "prepared/validation/manifest.json").is_file()
    assert events == ["closed"]


def test_revision_reaches_builder_and_stream(monkeypatch):
    import sys
    from types import SimpleNamespace

    import decoderlab.data.preparation.fineweb as module

    # This checks revision forwarding through the mocked provider, not Parquet
    # I/O. Keep it independent of optional backends without skipping the contract.
    for name, version in (("datasets", "5.0.0"), ("pyarrow", "23.0.0")):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(__version__=version))
    builder = Mock(
        return_value=SimpleNamespace(
            config=SimpleNamespace(data_files={"train": ["remote"]}),
            info=SimpleNamespace(splits={"train": SimpleNamespace(num_examples=8)}),
        )
    )
    monkeypatch.setattr(module, "load_dataset_builder", builder)
    monkeypatch.setattr(
        module,
        "iter_parquet_records",
        lambda paths: (row for row in [{"text": "hello"}]),
    )
    assert list(module.iter_fineweb_text(revision="commit-sha")) == ["hello"]
    assert module.get_dataset_document_count(revision="commit-sha") == 8
    assert all(
        call.kwargs["revision"] == "commit-sha" for call in builder.call_args_list
    )


def test_prepare_revision_is_recorded_in_manifests(prepared, tmp_path, monkeypatch):
    import json

    import decoderlab.data.preparation.pipeline as module

    tokenizer_path, _, _ = prepared
    stream = Mock(
        side_effect=lambda **kwargs: (text for text in ["Once upon a time."] * 4)
    )
    monkeypatch.setattr(module, "iter_fineweb_text", stream)
    output = tmp_path / "revision-data"
    module.prepare_data(
        tokenizer_path,
        output,
        max_documents=4,
        validation_every=2,
        revision="commit-sha",
    )
    assert stream.call_args.kwargs["revision"] == "commit-sha"
    for split in ("train", "validation"):
        assert (
            json.loads((output / split / "manifest.json").read_text())[
                "dataset_revision"
            ]
            == "commit-sha"
        )
