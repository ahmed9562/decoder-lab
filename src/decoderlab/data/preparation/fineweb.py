"""Stream text documents from FineWeb-Edu."""

from __future__ import annotations

import gc
from collections.abc import Generator, Iterable


def iter_parquet_records(paths: Iterable[str]) -> Generator[dict, None, None]:
    """Read ordered shards synchronously; never create an Arrow Dataset scanner."""
    try:
        import fsspec
        from pyarrow import parquet
    except ImportError as exc:
        raise ImportError("FineWeb requires the project [data-prep] extra") from exc

    for path in paths:
        with fsspec.open(str(path), "rb") as source:
            reader = parquet.ParquetFile(source, pre_buffer=False)
            batches = None
            try:
                available = reader.schema_arrow.names
                if "text" not in available:
                    raise TypeError("FineWeb Parquet shard is missing the text column")
                columns = [
                    name for name in ("text", "token_count") if name in available
                ]
                batches = reader.iter_batches(
                    batch_size=64,
                    columns=columns,
                    use_threads=False,
                )
                for batch in batches:
                    yield from batch.to_pylist()
            finally:
                try:
                    close = getattr(batches, "close", None)
                    if close is not None:
                        close()
                finally:
                    # We opened the file, so close the C++ reader even though
                    # Arrow regards the supplied Python handle as externally owned.
                    reader.close(force=True)


def iter_fineweb_records(
    config: str, split: str, revision: str | None = None
) -> Generator[dict, None, None]:
    """Resolve Hub metadata, then own the lifetime of sequential Parquet readers."""
    try:
        import datasets
        import pyarrow
    except ImportError as exc:
        raise ImportError("FineWeb requires the project [data-prep] extra") from exc
    validate_streaming_versions(datasets.__version__, pyarrow.__version__)
    builder = load_dataset_builder(
        DATASET_NAME,
        name=config,
        **({"revision": revision} if revision is not None else {}),
    )
    data_files = builder.config.data_files
    paths = data_files.get(split) if data_files else None
    if not paths:
        raise ValueError(
            f"FineWeb configuration {config!r} has no files for split {split!r}"
        )
    paths = [paths] if isinstance(paths, str) else list(paths)
    # Preserve the builder's order; changing shard order changes document splitting.
    records = iter_parquet_records(paths)
    try:
        yield from records
    finally:
        records.close()


def validate_streaming_versions(datasets_version: str, arrow_version: str) -> None:
    """Keep online verification within the declared backend compatibility range."""
    from packaging.version import Version

    if Version(datasets_version) < Version("5.0") or not (
        Version("21") <= Version(arrow_version) <= Version("24.0.0")
    ):
        raise RuntimeError(
            "FineWeb streaming requires datasets>=5.0 and pyarrow>=21,<=24.0.0 "
            "for the supported online Parquet backend; found "
            f"datasets={datasets_version}, pyarrow={arrow_version}. "
            "Install the project's [data-prep] extra in a separate environment "
            "from historical model-comparison dependencies."
        )


def load_dataset_builder(*args, **kwargs):
    try:
        from datasets import load_dataset_builder as implementation
    except ImportError as exc:
        raise ImportError(
            'FineWeb requires pip install "decoderlab[data-prep]"'
        ) from exc
    return implementation(*args, **kwargs)


DATASET_NAME = "HuggingFaceFW/fineweb-edu"


def get_dataset_document_count(
    config: str = "sample-10BT",
    split: str = "train",
    revision: str | None = None,
) -> int | None:
    """Return the dataset split's advertised row count, if available.

    This queries dataset metadata rather than iterating over the dataset.
    Returns None when the count is unavailable or metadata cannot be read.
    """
    try:
        builder = load_dataset_builder(
            DATASET_NAME,
            name=config,
            **({"revision": revision} if revision is not None else {}),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(
            f"Warning: unable to determine dataset size: {exc}",
            flush=True,
        )
        return None

    splits = builder.info.splits

    if splits is None:
        return None

    split_info = splits.get(split)

    if split_info is None:
        return None

    count = split_info.num_examples

    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        return None

    return count


def iter_fineweb_text(
    config: str = "sample-10BT",
    split: str = "train",
    max_documents: int | None = None,
    max_tokens: int | None = None,
    revision: str | None = None,
) -> Generator[str, None, None]:
    """Stream text documents from FineWeb-Edu.

    Exactly one of max_documents or max_tokens may be specified.

    max_documents limits the number of yielded documents.

    max_tokens limits the sum of FineWeb's source `token_count` metadata.
    It does not represent the number of tokens produced by the DecoderLab
    tokenizer.

    If neither limit is specified, the entire selected split is streamed.
    """

    if max_documents is not None and max_tokens is not None:
        raise ValueError("Specify either max_documents or max_tokens, not both.")

    if max_documents is not None and max_documents < 1:
        raise ValueError("max_documents must be positive.")

    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be positive.")

    dataset = iter_fineweb_records(
        config, split, **({"revision": revision} if revision is not None else {})
    )

    source_token_count = 0

    iterator = iter(dataset)
    try:
        for index, example in enumerate(iterator, start=1):
            text = example.get("text")

            if not isinstance(text, str):
                raise TypeError(
                    f"FineWeb example {index} is missing a valid string 'text' field."
                )

            if max_tokens is not None:
                document_tokens = example.get("token_count")

                if (
                    isinstance(document_tokens, bool)
                    or not isinstance(document_tokens, int)
                    or document_tokens < 0
                ):
                    raise ValueError(
                        f"FineWeb example {index} is missing a valid integer "
                        "'token_count' field required for the source-token limit."
                    )

                if source_token_count + document_tokens > max_tokens:
                    break

                source_token_count += document_tokens

            yield text
            if max_documents is not None and index >= max_documents:
                break
    finally:
        # Close before interpreter finalization, including caller cancellation and
        # exceptions. Collect the upstream fragment cycles while Python is alive.
        # This mirrors the lifetime workaround in huggingface/datasets#8176.
        try:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
        finally:
            close = None
            iterator = None
            dataset = None
            gc.collect()
