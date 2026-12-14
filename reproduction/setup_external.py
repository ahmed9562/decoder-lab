"""Prepare hash-verified external architecture definitions with explicit opt-in."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def extract(source):
    classes = []
    expected = {"CausalSelfAttention", "MLP", "Block", "GPTConfig", "GPT"}
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name in expected:
            if node.name == "GPT":
                node.body = [
                    item
                    for item in node.body
                    if isinstance(item, ast.FunctionDef)
                    and item.name in ("__init__", "_init_weights", "forward")
                ]
                if len(node.body) != 3:
                    raise ValueError("External GPT class schema changed")
            classes.append(node)
    if {node.name for node in classes} != expected:
        raise ValueError("External model class schema changed")
    header = (
        '# ruff: noqa\n"""Frozen third-party model definitions; see EXTERNAL_SOURCE.json. No training entry point."""\n'
        "from dataclasses import dataclass\nimport torch\nimport torch.nn as nn\nfrom torch.nn import functional as F\n\n"
    )
    # Historical frozen definitions used CRLF. Preserve that exact hash on
    # Linux as well as Windows, independently of platform text-write defaults.
    return (
        (header + ast.unparse(ast.Module(body=classes, type_ignores=[])) + "\n")
        .replace("\n", "\r\n")
        .encode()
    )


def prepare(study, *, source=None, download=False):
    study = Path(study).resolve()
    metadata = json.loads((study / "EXTERNAL_SOURCE.json").read_text(encoding="utf-8"))
    if (source is None) == (not download):
        raise ValueError("Choose exactly one of --source or --download")
    if download:
        url = (
            "https://raw.githubusercontent.com/Hrishikesh19032004/GPT2_124M_Model/"
            + metadata["revision"]
            + "/"
            + metadata["source_file"]
        )
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    else:
        if source is None:
            raise ValueError("Local source path is required")
        raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["source_sha256"]:
        raise ValueError("External source SHA-256 mismatch")
    generated = extract(raw.decode("utf-8"))
    if hashlib.sha256(generated).hexdigest() != metadata["generated_sha256"]:
        raise ValueError(
            "Extracted definitions mismatch; use the recorded Python 3.13 environment"
        )
    destination = study / "external_model.py"
    if destination.exists():
        if destination.read_bytes() != generated:
            raise FileExistsError(destination)
    else:
        destination.write_bytes(generated)
    print("Verified external definitions:", destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="Local pinned original source file")
    group.add_argument(
        "--download", action="store_true", help="Explicitly fetch pinned source only"
    )
    args = parser.parse_args()
    prepare(args.study, source=args.source, download=args.download)


if __name__ == "__main__":
    main()
