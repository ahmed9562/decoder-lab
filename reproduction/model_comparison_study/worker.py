"""Fresh-process CPU adapter check or GPU independent-harness evaluation."""

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import traceback
from pathlib import Path

from setup_resources import sha, write

TASK = "hellaswag_shared"


def task_config(path):
    from lm_eval.tasks.hellaswag.utils import process_docs  # pyright: ignore[reportMissingImports] -- optional reproduction setup

    return {
        "task": TASK,
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"validation": str(Path(path).resolve())}},
        "validation_split": "validation",
        "output_type": "multiple_choice",
        "process_docs": process_docs,
        "doc_to_text": "{{query}}",
        "doc_to_target": "{{label}}",
        "doc_to_choice": "choices",
        "metric_list": [
            {"metric": m, "aggregation": "mean", "higher_is_better": True}
            for m in ("acc", "acc_norm")
        ],
        "metadata": {
            "version": 1.0,
            "source": "pinned official hellaswag YAML; dataset source replaced with locked local validation only",
        },
    }


def evaluate(lm, data, limit, batch_size):
    import lm_eval  # pyright: ignore[reportMissingImports] -- optional reproduction setup

    result = lm_eval.simple_evaluate(
        model=lm,
        tasks=[task_config(data)],
        num_fewshot=0,
        limit=limit,
        batch_size=batch_size,
        log_samples=True,
        bootstrap_iters=1000,
        random_seed=42,
        numpy_random_seed=42,
        torch_random_seed=42,
        fewshot_random_seed=42,
        apply_chat_template=False,
    )
    if result is None:
        raise ValueError("Harness returned no result")
    return result


def serial(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def cpu_check(settings, lock):
    import torch
    from adapter import hflm, native_tokenizer, wrap_native

    from decoderlab.checkpoints.io import artifact_paths
    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.config import GPTConfig
    from decoderlab.model import DecoderLab

    # Only trusted local metadata to locate tokenizer; never load a GPU model.
    _, _, native_tok, state = load_best_model(settings["checkpoint"], "cpu")
    _, path = artifact_paths(settings["checkpoint"], state)
    del state
    tok = native_tokenizer(path)
    strings = [
        "",
        "hello world",
        " leading space",
        "trailing ",
        "é漢字\n",
        "<|endoftext|>",
    ]
    raw = [
        json.loads(line)
        for line in Path(lock["dataset"]["path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    for row in raw:
        strings.extend([row["ctx_a"], row["ctx_b"], *row["endings"]])
    assert all(
        tok.encode(text, add_special_tokens=False) == native_tok.encode(text)
        for text in strings
    )
    assert len(tok) == native_tok.vocab_size
    torch.manual_seed(42)
    model = DecoderLab(GPTConfig(native_tok.vocab_size, 16, 12, 3, 1, 0.0)).eval()
    wrapped = wrap_native(model, tok)
    inputs = torch.tensor([[1, 2, 3], [3, 2, 1]])
    with torch.inference_mode():
        torch.testing.assert_close(
            wrapped(inputs).logits, model(inputs)[0], rtol=0, atol=0
        )
    lm = hflm(wrapped, tok, batch_size=1, max_length=16)
    # Actual HFLM scoring of short and left-truncated synthetic requests.
    from lm_eval.api.instance import Instance  # pyright: ignore[reportMissingImports] -- optional reproduction setup

    tests = [("A short context", " continues."), ("long context " * 20, " end")]
    requests = [
        Instance(request_type="loglikelihood", doc={}, arguments=pair, idx=i)
        for i, pair in enumerate(tests)
    ]
    observed = lm.loglikelihood(requests)
    from adapter import forward_reference

    for pair, actual in zip(tests, observed, strict=True):
        context, ending = lm._encode_pair(*pair)
        expected = forward_reference(lm, context, ending)
        assert abs(actual[0] - expected[0]) <= 0.001 and actual[1] == expected[1]
    assert not torch.cuda.is_initialized()
    return {
        "tokenizer_strings_checked": len(strings),
        "wrapper_logits_exact": True,
        "actual_hflm_short_and_truncated_checks": len(tests),
        "cuda_initialized": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--run-gpu", action="store_true")
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    settings, job = request["settings"], request["job"]
    sys.path.insert(0, str(Path(settings["repo"]) / "src"))
    lock = json.loads(
        (Path(settings["resources"]) / "resources.json").read_text(encoding="utf-8")
    )
    output = args.request.parent
    report = {"status": "starting", "job": job}
    path = output / "report.json"
    write(path, report)
    try:
        os.environ.update(
            HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
        )
        os.environ.pop("DECODERLAB_DDP_CPU", None)
        os.environ.update(USE_TF="0", USE_FLAX="0")
        import lm_eval  # pyright: ignore[reportMissingImports] -- optional reproduction setup
        import torch

        assert lm_eval.__file__ is not None
        assert (
            Path(lm_eval.__file__)
            .resolve()
            .is_relative_to(Path(lock["harness"]).resolve())
        )
        commit = subprocess.check_output(
            ["git", "-C", lock["harness"], "rev-parse", "HEAD"], text=True
        ).strip()
        assert commit == settings["harness_commit"] == lock["harness_commit"]
        dirty = subprocess.check_output(
            ["git", "-C", lock["harness"], "status", "--porcelain"], text=True
        )
        if dirty.strip():
            raise ValueError("Pinned harness has tracked/untracked changes")
        torch.set_num_threads(1)
        actual_versions = {
            name: importlib.metadata.version(name) for name in lock["versions"]
        }
        if actual_versions != lock["versions"]:
            raise ValueError(
                "Installed dependencies changed since setup; rerun setup and review identity"
            )
        report.update(
            harness_commit=commit,
            versions=lock["versions"],
            dataset_sha256=sha(lock["dataset"]["path"]),
        )
        assert report["dataset_sha256"] == lock["dataset"]["sha256"]
        if job["case"] == "cpu":

            def forbidden():
                raise AssertionError("CPU gate attempted CUDA initialization")

            torch.cuda._lazy_init = forbidden
            report["checks"] = cpu_check(settings, lock)
        else:
            if not args.run_gpu or not torch.cuda.is_available():
                raise RuntimeError("GPU execution required: CUDA required")
            torch.cuda.set_device(0)
            torch.manual_seed(42)
            from adapter import (
                forward_reference,
                hflm,
                native_tokenizer,
                score_pair,
                wrap_native,
            )

            if job["model"] == "decoderlab":
                from decoderlab.checkpoints.io import artifact_paths
                from decoderlab.checkpoints.loading import load_best_model
                from decoderlab.model import DecoderLab

                cfg, _, native_tok, state = load_best_model(
                    settings["checkpoint"], "cpu"
                )
                config_path, tok_path = artifact_paths(settings["checkpoint"], state)
                native = DecoderLab(cfg)
                native.load_state_dict(state["model"])
                del state
                tok = native_tokenizer(tok_path)
                model = wrap_native(native, tok).float().to("cuda:0").eval()
                report["artifacts"] = {
                    "checkpoint": sha(Path(settings["checkpoint"]) / "best.pt"),
                    "config": sha(config_path),
                    "tokenizer": sha(tok_path),
                }
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports] -- optional reproduction setup

                info = lock["models"][job["model"]]
                if info["status"] != "ready":
                    raise ValueError("External model resource unavailable")
                tok = AutoTokenizer.from_pretrained(
                    info["path"],
                    local_files_only=True,
                    trust_remote_code=False,
                    use_fast=True,
                )
                model = (
                    AutoModelForCausalLM.from_pretrained(
                        info["path"],
                        local_files_only=True,
                        trust_remote_code=False,
                        use_safetensors=info["use_safetensors"],
                        torch_dtype=torch.float32,
                        attn_implementation="eager",
                    )
                    .to("cuda:0")
                    .eval()
                )
                report["artifacts"] = {
                    "hub": info["hub"],
                    "revision": info["revision"],
                    "files": info["files"],
                }
            lm = hflm(
                model,
                tok,
                batch_size=settings["batch_size"],
                max_length=settings["context"],
            )
            report.update(
                parameters=sum(p.numel() for p in model.parameters()),
                gpu=torch.cuda.get_device_name(),
                dtype=str(next(model.parameters()).dtype),
                max_length=lm.max_length,
                eos_token_id=tok.eos_token_id,
                special_token_policy="add_bos_token=False; no chat template; harness pair tokenization",
            )
            if job["case"] == "diagnostics":
                from diagnostics import run_diagnostics

                report["diagnostics"] = run_diagnostics(
                    lm, settings, job, lock, report, output
                )
                report["status"] = "completed"
                return
            result = evaluate(
                lm,
                lock["dataset"]["path"],
                settings["gate_examples"] if job["case"] == "gate" else None,
                batch_size=settings["batch_size"],
            )
            (output / "harness_results.json").write_text(
                json.dumps(result, default=serial, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            samples = result["samples"][TASK]
            expected_count = (
                settings["gate_examples"] if job["case"] == "gate" else 10042
            )
            assert len(samples) == expected_count
            rows = []
            differences = []
            overflow = 0
            native_comparisons = []
            pair_audit = []
            for sample in samples:
                doc = sample["doc"]
                query = doc["query"]
                choices = doc["choices"]
                scores = [
                    score_pair(response)[0] for response in sample["filtered_resps"]
                ]
                assert len(scores) == 4 and all(math.isfinite(v) for v in scores)
                label = int(doc["label"])
                norm = [
                    score / len(choice)
                    for score, choice in zip(scores, choices, strict=True)
                ]
                prediction = max(range(4), key=scores.__getitem__)
                pred_norm = max(range(4), key=norm.__getitem__)
                for i, choice in enumerate(choices):
                    context, ending = lm._encode_pair(query, " " + choice)
                    overflow += int(len(context) + len(ending) > 1025)
                    if job["case"] == "gate":
                        score, greedy = forward_reference(lm, context, ending)
                        actual = score_pair(sample["filtered_resps"][i])
                        differences.append(abs(score - actual[0]))
                        pair_audit.append(
                            {
                                "id": sample["doc_id"],
                                "choice": i,
                                "context_tokens": context,
                                "ending_tokens": ending,
                                "harness_score": actual[0],
                                "reference_score": score,
                                "harness_greedy": actual[1],
                                "reference_greedy": greedy,
                            }
                        )
                        write(output / "pair_audit.json", pair_audit)
                        if abs(score - actual[0]) > 0.001 or greedy != actual[1]:
                            report["failed_check"] = {
                                "id": sample["doc_id"],
                                "choice": i,
                                "harness_score": actual[0],
                                "reference_score": score,
                                "absolute_difference": abs(score - actual[0]),
                                "harness_greedy": actual[1],
                                "reference_greedy": greedy,
                                "context_tokens": len(context),
                                "ending_tokens": len(ending),
                                "atol": 0.001,
                            }
                            write(path, report)
                            from lm_eval.api.instance import Instance  # pyright: ignore[reportMissingImports] -- optional reproduction setup

                            diagnostic_lm = hflm(
                                model, tok, batch_size=1, max_length=settings["context"]
                            )
                            one = diagnostic_lm.loglikelihood(
                                [
                                    Instance(
                                        request_type="loglikelihood",
                                        doc={},
                                        arguments=(query, " " + choice),
                                        idx=0,
                                    )
                                ]
                            )[0]
                            report["failed_check"]["single_batch_harness"] = list(one)
                            report["failed_check"][
                                "single_batch_difference_vs_reference"
                            ] = abs(one[0] - score)
                            raise AssertionError(
                                "Likelihood/greedy gate failed: "
                                + json.dumps(report["failed_check"])
                            )
                rows.append(
                    {
                        "id": sample["doc_id"],
                        "label": label,
                        "scores": scores,
                        "prediction": prediction,
                        "normalized_prediction": pred_norm,
                        "correct": prediction == label,
                        "normalized_correct": pred_norm == label,
                    }
                )
                if job["case"] == "gate" and job["model"] == "decoderlab":
                    from decoderlab.evaluation.hellaswag import Example, score_choices

                    context = tuple(native_tok.encode(query))
                    endings = tuple(tuple(native_tok.encode(" " + c)) for c in choices)
                    ex = Example(
                        context, endings, tuple(len(c) for c in choices), label
                    )
                    ours = score_choices(native, ex, 1024, 4, "cuda:0")
                    tokens_match = all(
                        (list(ex.context), list(ex.endings[i]))
                        == lm._encode_pair(query, " " + c)
                        for i, c in enumerate(choices)
                    )
                    native_comparisons.append(
                        {
                            "id": sample["doc_id"],
                            "same_tokens": tokens_match,
                            "native_scores": ours,
                            "harness_scores": scores,
                            "max_abs_difference": max(
                                abs(a - b) for a, b in zip(ours, scores, strict=True)
                            ),
                        }
                    )
            metrics = result["results"][TASK]
            assert (
                abs(sum(r["correct"] for r in rows) / len(rows) - metrics["acc,none"])
                < 1e-12
            )
            assert (
                abs(
                    sum(r["normalized_correct"] for r in rows) / len(rows)
                    - metrics["acc_norm,none"]
                )
                < 1e-12
            )
            write(output / "predictions.json", rows)
            if pair_audit:
                write(output / "pair_audit.json", pair_audit)
            report.update(
                metrics=metrics,
                examples=len(rows),
                overflow_candidates=overflow,
                gate_max_abs_difference=max(differences, default=0),
                native_scorer_comparison=native_comparisons,
                classification="Measured GPU result",
            )
            for comparison in native_comparisons:
                # Different tokenization is a protocol difference, not grounds to overwrite harness scores.
                if comparison["same_tokens"]:
                    assert comparison["max_abs_difference"] <= 0.001
        report["status"] = "completed"
    except BaseException as exc:
        report.update(
            status="oom" if type(exc).__name__ == "OutOfMemoryError" else "failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        write(path, report)


if __name__ == "__main__":
    main()
