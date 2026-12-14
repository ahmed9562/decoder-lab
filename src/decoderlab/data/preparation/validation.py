"Prepare FineWeb documents into train/validation token shards."

from __future__ import annotations

import argparse
from types import SimpleNamespace


def validate_args(args: argparse.Namespace | SimpleNamespace) -> None:
    if (
        getattr(args, "input", None) is not None
        and getattr(args, "revision", None) is not None
    ):
        raise ValueError("source.revision applies only to fineweb")
    for name in ("max_documents", "max_tokens"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")

    if args.max_documents is not None and args.max_tokens is not None:
        raise ValueError("Specify either --max-documents or --max-tokens, not both.")

    if args.target_tokens_per_shard < 1:
        raise ValueError("--target-tokens-per-shard must be positive.")

    if args.validation_every < 2:
        raise ValueError("--validation-every must be at least 2.")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")

    if args.log_every < 1:
        raise ValueError("--log-every must be positive.")
