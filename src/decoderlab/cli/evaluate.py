"Evaluate a saved best model on prepared data, HellaSwag, or both."

from __future__ import annotations

import argparse
import json

from decoderlab.evaluation.service import evaluate_checkpoint
from decoderlab.runtime.precision import PRECISIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokens-path", help="Override prepared dataset directory")
    parser.add_argument(
        "--precision", choices=PRECISIONS, help="Override saved evaluation precision"
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--eval-iters",
        type=int,
        help="Evaluation iterations per split; omitted uses the checkpoint evaluation.iterations",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Sequences per loss evaluation batch; omitted uses saved evaluation.batch_size, then training.batch_size",
    )
    parser.add_argument(
        "--hellaswag",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable HellaSwag; omitted uses checkpoint config",
    )
    parser.add_argument(
        "--hellaswag-only",
        action="store_true",
        help="Run only HellaSwag; enables it and skips loading prepared shards",
    )
    parser.add_argument(
        "--hellaswag-path",
        help="Local labeled validation JSONL; also enables HellaSwag",
    )
    parser.add_argument(
        "--hellaswag-max-examples", type=int, help="Example limit; 0 means full file"
    )
    parser.add_argument(
        "--hellaswag-batch-size", type=int, help="Scoring windows per forward pass"
    )
    parser.add_argument(
        "--hellaswag-batching",
        choices=("per_example", "cross_example", "length_bucketed"),
        help="Candidate grouping; omitted retains checkpoint config",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_checkpoint(
                args.checkpoint,
                tokens_path=args.tokens_path,
                precision=args.precision,
                device=args.device,
                eval_iters=args.eval_iters,
                batch_size=args.batch_size,
                hellaswag=args.hellaswag,
                hellaswag_path=args.hellaswag_path,
                hellaswag_max_examples=args.hellaswag_max_examples,
                hellaswag_batch_size=args.hellaswag_batch_size,
                hellaswag_only=args.hellaswag_only,
                hellaswag_batching=args.hellaswag_batching,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
