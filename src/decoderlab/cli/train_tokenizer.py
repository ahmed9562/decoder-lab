"Standalone tokenizer training entry point."

from __future__ import annotations

import argparse
from pathlib import Path

from decoderlab.tokenizer.training import train_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer on FineWeb-Edu."
    )

    parser.add_argument(
        "--config",
        "--config-file",
        type=str,
        default=None,
        help="YAML config path, or legacy FineWeb-Edu configuration name.",
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        required=False,
        help="Target BPE vocabulary size.",
    )

    parser.add_argument(
        "--output",
        type=str,
        required=False,
        help="Path for the saved tokenizer.",
    )

    parser.add_argument(
        "--max-documents",
        type=int,
        default=None,
        help="Maximum number of documents used for tokenizer training.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum FineWeb-reported tokens used for tokenizer training.",
    )

    parser.add_argument(
        "--input", type=Path, help="Local .txt or .jsonl; omit for FineWeb-Edu"
    )
    parser.add_argument("--min-frequency", type=int, default=None)
    parser.add_argument("--revision", help="FineWeb Hub commit or revision")
    args = parser.parse_args()
    if args.config and (
        Path(args.config).suffix.lower() in {".yaml", ".yml"}
        or Path(args.config).is_file()
    ):
        if any(
            value is not None
            for value in (
                args.vocab_size,
                args.output,
                args.max_documents,
                args.max_tokens,
                args.input,
                args.min_frequency,
                args.revision,
            )
        ):
            parser.error("Use a YAML config or individual flags, not both")
        from decoderlab.config_schema import preparation_options

        train_tokenizer(**preparation_options(args.config, "tokenizer"))
        return
    if args.vocab_size is None or args.output is None:
        parser.error("Provide --config CONFIG.yaml, or both --vocab-size and --output")

    if args.max_documents is not None and args.max_tokens is not None:
        parser.error("Specify either --max-documents or --max-tokens, not both.")
    if args.max_documents is not None and args.max_documents < 1:
        parser.error("--max-documents must be positive.")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive.")

    train_tokenizer(
        output_path=args.output,
        vocab_size=args.vocab_size,
        config=args.config or "sample-10BT",
        max_documents=args.max_documents,
        max_tokens=args.max_tokens,
        input_path=args.input,
        min_frequency=1 if args.min_frequency is None else args.min_frequency,
        revision=args.revision,
    )


if __name__ == "__main__":
    main()
