"""DecoderLab training CLI."""

from __future__ import annotations

import argparse

from ..config import load_config
from ..training.train import train


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(description="Train a DecoderLab model.")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML config file.",
    )

    return parser


def main() -> None:
    """Run the training CLI."""

    parser = build_parser()

    args = parser.parse_args()

    (
        gpt_config,
        train_config,
        resume_config,
    ) = load_config(args.config)

    train(
        gpt_config,
        train_config,
        resume_config,
    )


if __name__ == "__main__":
    main()
