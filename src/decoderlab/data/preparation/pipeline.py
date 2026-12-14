"Prepare FineWeb documents into train/validation token shards."

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from decoderlab.data.preparation.fineweb import (
    get_dataset_document_count,
    iter_fineweb_text,
)
from decoderlab.data.preparation.local import iter_local_text
from decoderlab.data.preparation.shards import TokenShardWriter
from decoderlab.data.preparation.validation import validate_args
from decoderlab.tokenizer import FastBPETokenizer


def batched(iterable, batch_size: int):
    """Yield lists containing up to batch_size items."""
    iterator = iter(iterable)

    while batch := list(islice(iterator, batch_size)):
        yield batch


def format_duration(seconds: float | None) -> str:
    """Format seconds as HH:MM:SS, or ? when unknown."""
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "?"

    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def make_progress_line(
    *,
    documents: int,
    tokens: int,
    train_documents: int,
    validation_documents: int,
    elapsed: float,
    target_documents: int | None,
    target_tokens: int | None,
) -> str:
    docs_per_second = documents / elapsed if elapsed > 0 else 0.0
    tokens_per_second = tokens / elapsed if elapsed > 0 else 0.0

    if target_documents is not None:
        progress = min(documents / target_documents, 1.0)
        remaining = (
            (target_documents - documents) / docs_per_second
            if docs_per_second > 0
            else None
        )
        progress_text = (
            f"{documents:,}/{target_documents:,} docs ({progress * 100:5.1f}%)"
        )
    elif target_tokens is not None:
        progress = min(tokens / target_tokens, 1.0)
        remaining = (
            (target_tokens - tokens) / tokens_per_second
            if tokens_per_second > 0
            else None
        )
        progress_text = f"{tokens:,}/{target_tokens:,} tokens ({progress * 100:5.1f}%)"
    else:
        remaining = None
        progress_text = f"{documents:,} docs"

    return (
        f"{progress_text} | "
        f"Speed: {docs_per_second:,.1f} docs/s, "
        f"{tokens_per_second:,.0f} tok/s | "
        f"Elapsed: {format_duration(elapsed)} | "
        f"ETA: {format_duration(remaining)} | "
        f"Train: {train_documents:,} | Val: {validation_documents:,}"
    )


def write_manifest(
    writer: TokenShardWriter,
    tokenizer: FastBPETokenizer,
    tokenizer_path: Path,
    *,
    split: str,
    dataset_config: str,
    source_split: str,
    documents: int,
    validation_every: int,
    batch_size: int,
    max_documents: int | None,
    max_tokens: int | None,
    estimated_dataset_documents: int | None,
    input_path: Path | None = None,
    revision: str | None = None,
) -> None:
    from decoderlab.checkpoints.io import sha256_file
    from decoderlab.tokenizer.identity import tokenizer_sha256

    manifest = {
        "tokenizer_sha256": tokenizer_sha256(tokenizer),
        "shards": [
            {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(writer.output_dir.glob("*.bin"))
        ],
        "format_version": 2,
        "split": split,
        "dataset": str(input_path.resolve())
        if input_path
        else "HuggingFaceFW/fineweb-edu",
        "dataset_config": dataset_config,
        **({"dataset_revision": revision} if revision is not None else {}),
        "source_split": source_split,
        "dtype": writer.dtype.name,
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "num_documents": documents,
        "num_tokens": writer.num_tokens,
        "num_shards": writer.num_shards,
        "target_tokens_per_shard": writer.target_tokens_per_shard,
        "tokenizer": str(tokenizer_path),
        "max_documents": max_documents,
        "max_tokens": max_tokens,
        "batch_size": batch_size,
        "validation_every": validation_every,
        "validation_policy": (
            f"Every {validation_every}th processed document goes to validation"
        ),
        "estimated_dataset_documents": estimated_dataset_documents,
    }

    (writer.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def prepare_data(
    tokenizer_path: str | Path,
    output_dir: str | Path,
    *,
    input_path: str | Path | None = None,
    dataset_config: str = "sample-10BT",
    split: str = "train",
    max_documents: int | None = None,
    max_tokens: int | None = None,
    target_tokens_per_shard: int = 100_000_000,
    validation_every: int = 100,
    dtype: str = "uint16",
    batch_size: int = 256,
    log_every: int = 1000,
    revision: str | None = None,
) -> None:
    """Prepare a fresh dataset independently of model training."""
    args = SimpleNamespace(
        tokenizer_path=Path(tokenizer_path),
        output_dir=Path(output_dir),
        input=Path(input_path) if input_path is not None else None,
        dataset_config=dataset_config,
        split=split,
        max_documents=max_documents,
        max_tokens=max_tokens,
        target_tokens_per_shard=target_tokens_per_shard,
        validation_every=validation_every,
        dtype=dtype,
        batch_size=batch_size,
        log_every=log_every,
        revision=revision,
    )
    validate_args(args)

    tokenizer_path = Path(args.tokenizer_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Output path already exists: {output_dir}. Choose a new --output-dir."
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = FastBPETokenizer.load(tokenizer_path)
    token_dtype = np.dtype(args.dtype)

    if tokenizer.vocab_size - 1 > np.iinfo(token_dtype).max:
        raise ValueError(
            f"Vocabulary size {tokenizer.vocab_size:,} does not fit in {args.dtype}."
        )

    # Determine the best available document target for progress estimation.
    # A user-supplied limit always takes precedence.
    dataset_document_count = None

    if args.input is None and args.max_documents is None and args.max_tokens is None:
        print("Checking dataset size...", flush=True)
        dataset_document_count = get_dataset_document_count(
            config=args.dataset_config,
            split=args.split,
            **({"revision": revision} if revision is not None else {}),
        )

        if dataset_document_count is not None:
            print(
                f"Dataset metadata reports approximately "
                f"{dataset_document_count:,} documents.",
                flush=True,
            )
        else:
            print(
                "Dataset size unavailable; ETA will be unknown.",
                flush=True,
            )

    target_documents = (
        args.max_documents if args.max_documents is not None else dataset_document_count
    )

    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.tmp-",
            dir=output_dir.parent,
        )
    )

    writers: dict[str, TokenShardWriter] = {}
    closed_writer_ids: set[int] = set()

    def close_writers() -> None:
        for writer in writers.values():
            writer_id = id(writer)
            if writer_id not in closed_writer_ids:
                writer.close()
                closed_writer_ids.add(writer_id)

    start_time = time.perf_counter()
    processed_documents = 0
    total_tokens = 0
    document_counts = {"train": 0, "validation": 0}
    next_log = args.log_every

    try:
        writers = {
            "train": TokenShardWriter(
                staging_dir / "train",
                args.target_tokens_per_shard,
                prefix="train",
                dtype=args.dtype,
            ),
            "validation": TokenShardWriter(
                staging_dir / "validation",
                args.target_tokens_per_shard,
                prefix="validation",
                dtype=args.dtype,
            ),
        }

        print(
            f"Preparing FineWeb-Edu | batch={args.batch_size} | output={output_dir}",
            flush=True,
        )

        documents = (
            iter_local_text(args.input, args.max_documents)
            if args.input is not None
            else iter_fineweb_text(
                config=args.dataset_config,
                split=args.split,
                max_documents=args.max_documents,
                revision=revision,
            )
        )

        try:
            stop_processing = False

            for text_batch in batched(documents, args.batch_size):
                encoded_batch = tokenizer.encode_batch(text_batch)

                for token_ids in encoded_batch:
                    # Count EOS as part of the output token budget.
                    token_ids.append(tokenizer.eos_token_id)
                    document_tokens = len(token_ids)

                    if (
                        args.max_tokens is not None
                        and total_tokens + document_tokens > args.max_tokens
                    ):
                        stop_processing = True
                        break

                    next_index = processed_documents + 1
                    destination = (
                        "validation"
                        if next_index % args.validation_every == 0
                        else "train"
                    )

                    writers[destination].add_document(token_ids)

                    processed_documents += 1
                    document_counts[destination] += 1
                    total_tokens += document_tokens

                elapsed = time.perf_counter() - start_time

                if processed_documents >= next_log or stop_processing:
                    line = make_progress_line(
                        documents=processed_documents,
                        tokens=total_tokens,
                        train_documents=document_counts["train"],
                        validation_documents=document_counts["validation"],
                        elapsed=elapsed,
                        target_documents=target_documents,
                        target_tokens=args.max_tokens,
                    )
                    print(line, flush=True)

                    while next_log <= processed_documents:
                        next_log += args.log_every

                if stop_processing:
                    break

        finally:
            close = getattr(documents, "close", None)
            if close is not None:
                close()

        # Always show a final progress line, even for small runs.
        elapsed = time.perf_counter() - start_time
        line = make_progress_line(
            documents=processed_documents,
            tokens=total_tokens,
            train_documents=document_counts["train"],
            validation_documents=document_counts["validation"],
            elapsed=elapsed,
            target_documents=target_documents,
            target_tokens=args.max_tokens,
        )
        print(f"\r{line:<180}", flush=True)
        print()

        if not document_counts["train"] or not document_counts["validation"]:
            raise ValueError(
                "Preparation produced an empty train or validation split. "
                "Increase the data limit or adjust --validation-every. "
                "The incomplete staging output will be discarded."
            )

        close_writers()

        for output_split, writer in writers.items():
            write_manifest(
                writer,
                tokenizer,
                tokenizer_path,
                split=output_split,
                dataset_config=args.dataset_config,
                source_split=args.split,
                documents=document_counts[output_split],
                validation_every=args.validation_every,
                batch_size=args.batch_size,
                max_documents=args.max_documents,
                max_tokens=args.max_tokens,
                estimated_dataset_documents=dataset_document_count,
                input_path=args.input,
                **({"revision": revision} if revision is not None else {}),
            )

        # Atomic publication when staging and destination share a filesystem.
        # Never replace an existing output directory.
        if output_dir.exists():
            raise FileExistsError(
                f"Output path appeared during preparation: {output_dir}"
            )

        os.rename(staging_dir, output_dir)

        elapsed = time.perf_counter() - start_time
        docs_per_second = processed_documents / elapsed if elapsed > 0 else 0.0
        tokens_per_second = total_tokens / elapsed if elapsed > 0 else 0.0

        print("Preparation complete")
        print(f"  Output:    {output_dir}")
        print(f"  Documents: {processed_documents:,}")
        print(f"  Tokens:    {total_tokens:,}")
        print(
            f"  Train:     {document_counts['train']:,} documents, "
            f"{writers['train'].num_tokens:,} tokens, "
            f"{writers['train'].num_shards:,} shards"
        )
        print(
            f"  Validation: {document_counts['validation']:,} documents, "
            f"{writers['validation'].num_tokens:,} tokens, "
            f"{writers['validation'].num_shards:,} shards"
        )
        print(
            f"  Time:      {format_duration(elapsed)} | "
            f"Speed: {docs_per_second:,.1f} docs/s, "
            f"{tokens_per_second:,.0f} tok/s"
        )

    except BaseException:
        for writer in writers.values():
            if id(writer) not in closed_writer_ids:
                try:
                    writer.close()
                    closed_writer_ids.add(id(writer))
                except OSError as cleanup_error:
                    print(
                        f"Warning: failed to close writer during cleanup: "
                        f"{cleanup_error}",
                        flush=True,
                    )
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
