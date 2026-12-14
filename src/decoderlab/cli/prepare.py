"Prepare FineWeb documents into train/validation token shards."

from __future__ import annotations

import argparse
from pathlib import Path

from decoderlab.data.preparation.pipeline import (
    prepare_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare FineWeb-Edu documents as DecoderLab token shards."
    )
    parser.add_argument(
        "--config",
        "--config-file",
        help="Preparation YAML; do not combine with other flags",
    )
    parser.add_argument(
        "--input", type=Path, help="Local .txt or .jsonl; omit for FineWeb-Edu"
    )
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset-config", default="sample-10BT")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--target-tokens-per-shard",
        type=int,
        default=100_000_000,
    )
    parser.add_argument("--validation-every", type=int, default=100)
    parser.add_argument(
        "--dtype",
        choices=("uint16", "uint32"),
        default="uint16",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Number of documents tokenized in each batch.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1000,
        help="Refresh progress after approximately this many documents.",
    )
    parser.add_argument("--revision", help="FineWeb Hub commit or revision")
    args = parser.parse_args()
    if args.config:
        import sys

        other_flags = [
            value
            for value in sys.argv[1:]
            if value.startswith("--")
            and value.split("=", 1)[0] not in {"--config", "--config-file"}
        ]
        if other_flags:
            parser.error("Use a YAML config or individual flags, not both")
        from decoderlab.config_schema import preparation_options

        options = preparation_options(args.config, "prepare")
        options["input"] = options.pop("input_path")
        return argparse.Namespace(**options)
    if args.tokenizer_path is None or args.output_dir is None:
        parser.error(
            "Provide --config CONFIG.yaml, or both --tokenizer-path and --output-dir"
        )
    return args


def main() -> None:
    options = vars(parse_args())
    options.pop("config", None)
    options["input_path"] = options.pop("input")
    prepare_data(**options)


if __name__ == "__main__":
    main()
