"""Streaming local datasets: one document per text line or JSONL record."""

from __future__ import annotations

import json
from pathlib import Path


def iter_local_text(path: str | Path, max_documents: int | None = None):
    path = Path(path)
    if max_documents is not None and max_documents < 1:
        raise ValueError("max_documents must be positive")
    if path.suffix.lower() not in {".txt", ".jsonl"}:
        raise ValueError("Local input must be .txt or .jsonl")
    with path.open(encoding="utf-8") as stream:
        documents = 0
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if path.suffix.lower() == ".jsonl":
                record = json.loads(line)
                text = record.get("text") if isinstance(record, dict) else None
                if not isinstance(text, str):
                    raise ValueError(f"Line {line_number} needs a string text field")
            else:
                text = line.rstrip("\r\n")
            yield text
            documents += 1
            if max_documents is not None and documents >= max_documents:
                break
