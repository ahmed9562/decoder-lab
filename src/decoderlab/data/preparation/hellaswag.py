"Explicitly export labeled HellaSwag validation data to offline JSONL."

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def load_validation():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            'HellaSwag download requires pip install "decoderlab[data-prep]"'
        ) from exc
    return load_dataset("Rowan/hellaswag", split="validation", streaming=True)


def prepare_hellaswag(output: str | Path, max_examples: int = 0) -> int:
    """Download/export once; zero means all examples. Never overwrite output."""
    if type(max_examples) is not int or max_examples < 0:
        raise ValueError("max_examples must be a nonnegative integer")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            count = 0
            for example in load_validation():
                stream.write(json.dumps(example, ensure_ascii=False) + "\n")
                count += 1
                if max_examples and count >= max_examples:
                    break
            if not count:
                raise ValueError("HellaSwag validation source returned no examples")
        # Same-volume publication without replacing an existing destination.
        os.link(temporary, output)
        return count
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
