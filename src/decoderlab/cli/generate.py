"Cli generate."

from __future__ import annotations

import argparse

from decoderlab.generation.service import generate
from decoderlab.runtime.precision import PRECISIONS


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Generate text from a trained DecoderLab checkpoint."
    )

    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument(
        "--greedy", action="store_true", help="Use argmax instead of sampling"
    )
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--tokens", type=int, default=300)

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--min-p", type=float, default=None)

    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--repetition-window",
        type=int,
        default=None,
    )

    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument(
        "--eos-token-id",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--no-kv-cache",
        action="store_true",
    )

    args = parser.parse_args()

    text = generate(
        checkpoint_dir=args.checkpoint,
        precision=args.precision,
        sampling=not args.greedy,
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
        prompt=args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        device=args.device,
        eos_token_id=args.eos_token_id,
        use_cache=not args.no_kv_cache,
    )

    print(text)


if __name__ == "__main__":
    main()
