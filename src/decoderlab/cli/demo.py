"""Offline end-to-end demonstration with synthetic text."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from decoderlab.config import GPTConfig, TrainConfig, save_config
from decoderlab.data.preparation.pipeline import prepare_data
from decoderlab.generation.service import generate
from decoderlab.tokenizer import FastBPETokenizer
from decoderlab.tokenizer.training import train_tokenizer
from decoderlab.training.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    texts = [
        (
            "Once upon a time a small robot learned to read. "
            "The robot read a story about the sun and the moon. "
            "Every day it learned a little more and wrote a new story."
        )
    ] * 40
    source = output / "corpus.txt"
    source.write_text("\n".join(texts), encoding="utf-8")
    tokenizer_path = output / "tokenizer.json"
    train_tokenizer(tokenizer_path, 128, "sample-10BT", None, None, source)
    tokenizer = FastBPETokenizer.load(tokenizer_path)
    prepare_data(
        tokenizer_path,
        output / "data",
        input_path=source,
        validation_every=5,
        target_tokens_per_shard=4096,
    )
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=16, n_embd=32, n_head=2, n_layer=1
    )
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(output / "data"),
        out_dir=str(output / "checkpoints"),
        train_tokens=128,
        batch_size=2,
        eval_tokens=64,
        eval_iters=1,
        checkpoint_tokens=64,
        device="cpu",
        compile=False,
    )
    config.lr_scheduler.warmup_tokens = 32
    save_config(model, config, output / "config.yaml")
    train(model, config)
    print(
        generate(
            str(output / "checkpoints"),
            "Once",
            12,
            temperature=1.0,
            top_k=10,
            device="cpu",
        )
    )


if __name__ == "__main__":
    main()
