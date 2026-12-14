"""Create a small local corpus and configs; does not start training."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/learning"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "corpus.txt"
    subjects = ["robot", "reader", "student", "builder", "traveler"]
    actions = ["reads a story", "opens a book", "writes a letter", "learns a word"]
    documents = [
        f"The {subject} {action}. Every day brings another small discovery."
        for _ in range(4)
        for subject in subjects
        for action in actions
    ]
    source.write_text("\n".join(documents) + "\n", encoding="utf-8")
    tokenizer = str(output / "tokenizer.json")
    shards = str(output / "shards")
    checkpoint = str(output / "checkpoints")
    configs = {
        "tokenizer": {
            "task": "tokenizer",
            "source": {"type": "local", "path": str(source)},
            "tokenizer": {"vocab_size": 128},
            "output": {"tokenizer_path": tokenizer},
        },
        "prepare": {
            "task": "prepare",
            "source": {"type": "local", "path": str(source)},
            "data": {"tokenizer_path": tokenizer},
            "output": {"directory": shards},
            "preparation": {"validation_every": 5, "target_tokens_per_shard": 512},
        },
        "train": {
            "task": "train",
            "data": {
                "tokenizer_path": tokenizer,
                "shards_dir": shards,
                "prefetch_batches": 2,
                "preload": False,
            },
            "model": {
                "block_size": 16,
                "embedding_dim": 32,
                "heads": 2,
                "layers": 1,
                "dropout": 0.0,
            },
            "training": {
                "total_tokens": 512,
                "batch_size": 2,
                "gradient_accumulation_steps": 2,
                "seed": 1337,
            },
            "scheduler": {"warmup_tokens": 64},
            "evaluation": {"interval_tokens": 128, "iterations": 1},
            "checkpoint": {"directory": checkpoint, "interval_tokens": 128},
            "runtime": {"device": "cpu"},
            "monitoring": {"profiling": False},
        },
        "resume": {
            "task": "resume",
            "resume": {"checkpoint_dir": checkpoint, "total_tokens": 768},
        },
    }
    for name, payload in configs.items():
        (output / f"{name}.yaml").write_text(
            yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
        )
    print(f"Created {output}; run the stages in docs/GUIDE.md.")


if __name__ == "__main__":
    main()
