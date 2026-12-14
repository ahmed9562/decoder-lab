"Explicitly export labeled HellaSwag validation data to offline JSONL."

from __future__ import annotations

import argparse
from pathlib import Path

from decoderlab.data.preparation.hellaswag import prepare_hellaswag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New labeled validation JSONL file"
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=0,
        help="Export prefix limit; 0 means full validation split",
    )
    args = parser.parse_args()
    count = prepare_hellaswag(args.output, args.max_examples)
    print(f"Exported {count} HellaSwag validation examples to {args.output}")


if __name__ == "__main__":
    main()
