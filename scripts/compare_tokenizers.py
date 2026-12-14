"""Compare saved DecoderLab tokenizers without retraining or modifying either input.

Exit 0 means runtime semantic identity; exit 1 means differences. Matching a finite
sample corpus alone never establishes identity or the historical training recipe.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SAMPLES = [
    "",
    "Hello, world!",
    " leading and trailing ",
    "a  b\tc\nd\r\n",
    "café cafe\u0301 中文 العربية",
    "🙂🚀",
    "0123 1.25 -7",
    "<|endoftext|>",
    "<|im_start|>user<|im_sep|>Hello<|im_end|>",
    "code = {'x': 1}\n    return code",
]


def compare(reference, candidate, samples=None):
    from decoderlab.tokenizer import load_tokenizer
    from decoderlab.tokenizer.identity import tokenizer_sha256

    reference, candidate = Path(reference), Path(candidate)
    left, right = load_tokenizer(reference), load_tokenizer(candidate)
    a, b = reference.read_bytes(), candidate.read_bytes()
    pa, pb = json.loads(a), json.loads(b)
    semantic = tokenizer_sha256(left) == tokenizer_sha256(right)
    # Wrapper declarations are reported separately from effective runtime state.
    declarations = pa.get("special_tokens") == pb.get("special_tokens")
    differences, errors = [], []
    corpus = list(SAMPLES if samples is None else samples)
    if not corpus or any(not isinstance(text, str) for text in corpus):
        raise ValueError("Provide a nonempty sequence of text samples")
    for index, text in enumerate(corpus):
        outcomes = []
        for tokenizer in (left, right):
            try:
                ids = tokenizer.encode(text)
                outcomes.append({"ids": ids, "decoded": tokenizer.decode(ids)})
            except Exception as exc:  # noqa: BLE001 - Report tokenizer backend failures per sample without aborting the comparison.
                outcomes.append({"error": type(exc).__name__, "message": str(exc)})
        if any("error" in outcome for outcome in outcomes):
            errors.append(
                {"sample": index, "reference": outcomes[0], "candidate": outcomes[1]}
            )
        if outcomes[0] != outcomes[1]:
            differences.append(
                {"sample": index, "reference": outcomes[0], "candidate": outcomes[1]}
            )
    return {
        "classification": "CPU tested",
        "reference_sha256": hashlib.sha256(a).hexdigest(),
        "candidate_sha256": hashlib.sha256(b).hexdigest(),
        "byte_identical": a == b,
        "semantic_identical": semantic,
        "declared_special_tokens_equal": declarations,
        "reference_semantic_sha256": tokenizer_sha256(left),
        "candidate_semantic_sha256": tokenizer_sha256(right),
        "samples": len(corpus),
        "behavior_equal_on_samples": not differences,
        "all_samples_encoded_successfully": not errors,
        "sample_errors": errors,
        "differences": differences,
        "limitation": "Finite samples are not proof of identity; even exact identity does not recover historical training provenance.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--corpus",
        type=Path,
        help="Optional UTF-8 TXT, one sample per line; replaces built-in samples",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New JSON file; existing files are never overwritten",
    )
    args = parser.parse_args()
    samples = (
        args.corpus.read_text(encoding="utf-8").splitlines() if args.corpus else None
    )
    result = compare(args.reference, args.candidate, samples)
    text = json.dumps(result, ensure_ascii=True, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)
    return (
        0
        if result["semantic_identical"] and result["declared_special_tokens_equal"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
