"""GPU ONLY: local JSONL + pinned local harness, native DecoderLab likelihood adapter.

No dataset/network download. This adapter uses the harness's pair tokenization
and multiple-choice metrics with an explicit fixed-window likelihood policy.
It is not a claim that DecoderLab is a Transformers AutoModel or HFLM backend.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import importlib
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def key(context, continuation):
    return hashlib.sha256(
        json.dumps([context, continuation], ensure_ascii=False).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "runs/checkpoint10B")
    parser.add_argument("--hellaswag-path", type=Path, required=True)
    parser.add_argument("--harness-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=16)
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("GPU execution required: --run-gpu required")
    if args.max_examples < 1:
        parser.error("Use a positive bounded example count")
    from reproduction.correctness.gpu_checks import _hash, safe_output

    output = safe_output(args.output, args.artifacts)
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_DATASETS_CACHE=str(output / "dataset_cache"),
    )
    checkout = args.harness_checkout.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain"], text=True
    ).strip():
        raise ValueError("Use a clean pinned harness checkout")
    sys.path.insert(0, str(ROOT / "src"))
    lm_eval = importlib.import_module("lm_eval")
    import torch

    TemplateLM = importlib.import_module("lm_eval.api.model").TemplateLM

    module_file = lm_eval.__file__
    if module_file is None or not Path(module_file).resolve().is_relative_to(checkout):
        raise ValueError("Installed lm_eval does not originate from --harness-checkout")
    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.evaluation.hellaswag import (
        clean_text,
        encode_example,
        score_choices,
    )
    from decoderlab.model import DecoderLab
    from reproduction.shared.hellaswag_reference_policy import score_fixed_window

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA environment is required")
    torch.cuda.set_device(0)
    config, _, tokenizer, state = load_best_model(args.artifacts, "cpu")
    model = DecoderLab(config).to("cuda:0").eval()
    model.load_state_dict(state["model"])
    observations = {}

    class NativeLM(TemplateLM):
        @property
        def eot_token_id(self):
            value = getattr(tokenizer, "eos_token_id", None)
            if value is None:
                raise ValueError("Harness adapter requires a tokenizer EOS token")
            return value

        def tok_encode(self, string, **kwargs):
            return tokenizer.encode(string)

        def _loglikelihood_tokens(self, requests, **kwargs):
            results = []
            for raw, context, continuation in requests:
                score = score_fixed_window(
                    model, context, continuation, config.block_size, "cuda:0"
                )
                observations[key(*raw)] = {
                    "context": list(context),
                    "ending": list(continuation),
                    "score": score,
                }
                results.append((score, False))
            return results

        def loglikelihood_rolling(self, *args, **kwargs):
            raise NotImplementedError("Multiple-choice evaluation only")

        def generate_until(self, *args, **kwargs):
            raise NotImplementedError("Multiple-choice evaluation only")

    utils = importlib.import_module("lm_eval.tasks.hellaswag.utils")
    task = {
        "task": "local_hellaswag",
        "dataset_path": "json",
        "dataset_kwargs": {
            "data_files": {"validation": str(args.hellaswag_path.resolve())}
        },
        "validation_split": "validation",
        "output_type": "multiple_choice",
        "process_docs": utils.process_docs,
        "doc_to_text": "{{query}}",
        "doc_to_target": "{{label}}",
        "doc_to_choice": "choices",
        "metric_list": [
            {"metric": "acc", "aggregation": "mean", "higher_is_better": True},
            {"metric": "acc_norm", "aggregation": "mean", "higher_is_better": True},
        ],
    }
    reference = lm_eval.simple_evaluate(
        model=NativeLM(),
        tasks=[task],
        num_fewshot=0,
        limit=args.max_examples,
        batch_size=1,
        log_samples=True,
        random_seed=1337,
        numpy_random_seed=1337,
        torch_random_seed=1337,
    )
    comparisons = []
    with args.hellaswag_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            example = encode_example(record, tokenizer)
            scores = score_choices(model, example, config.block_size, 8, "cuda:0")
            prompt = clean_text(
                record["activity_label"]
                + ": "
                + record["ctx_a"]
                + " "
                + record["ctx_b"].capitalize()
            )
            rows = []
            for index, ending in enumerate(record["endings"]):
                observed = observations[key(prompt, " " + clean_text(ending))]
                same_tokens = (
                    list(example.context) == observed["context"]
                    and list(example.endings[index]) == observed["ending"]
                )
                fits = (
                    len(example.context) + len(example.endings[index])
                    <= config.block_size + 1
                )
                rows.append(
                    {
                        "choice": index,
                        "same_tokens": same_tokens,
                        "short_example": fits,
                        "project_score": scores[index],
                        "reference_score": observed["score"],
                        "absolute_difference": abs(scores[index] - observed["score"]),
                    }
                )
            comparisons.append({"index": len(comparisons), "choices": rows})
            if len(comparisons) >= args.max_examples:
                break
    comparable = [
        r
        for e in comparisons
        for r in e["choices"]
        if r["same_tokens"] and r["short_example"]
    ]
    result = {
        "classification": "Measured GPU result",
        "harness_commit": commit,
        "dataset_sha256": _hash(args.hellaswag_path),
        "checkpoint_sha256": _hash(args.artifacts / "best.pt"),
        "tokenizer_sha256": _hash(args.artifacts / "tokenizer.json"),
        "comparisons": comparisons,
        "short_comparable_choices": len(comparable),
        "tolerance_absolute": 0.001,
        "short_comparable_passed": bool(comparable)
        and all(r["absolute_difference"] <= 0.001 for r in comparable),
        "qualifications": "Native likelihood adapter; not HFLM. Boundary-tokenization and long-context differences are reported, not silently aligned.",
    }
    (output / "harness_results.json").write_text(
        json.dumps(reference, indent=2, default=str)
    )
    (output / "parity.json").write_text(json.dumps(result, indent=2))
    if not result["short_comparable_passed"]:
        raise AssertionError(
            "No comparable short choices or score mismatch; inspect parity.json"
        )


if __name__ == "__main__":
    main()
