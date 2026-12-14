"""Semantic tokenizer identity (mapping, merges and processing configuration)."""

import hashlib
import json


def tokenizer_sha256(tokenizer):
    if hasattr(tokenizer, "_tokenizer"):
        payload = json.loads(tokenizer._tokenizer.to_str())
    elif hasattr(tokenizer, "chars"):
        payload = {"type": "char", "chars": tokenizer.chars}
    else:
        raise TypeError("Tokenizer does not expose a supported serializable identity")
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
