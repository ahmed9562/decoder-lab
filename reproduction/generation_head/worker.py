"""Single-GPU worker; public generation timing plus untimed diagnostic controls."""

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path

from runner import sha256, write_json


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--request", type=Path, required=True)
    return parser


def prompt_ids(tokenizer, length):
    text = "Public libraries provide books and educational resources. Learning involves reading, practice, and discussion. "
    ids = tokenizer.encode(text * (length + 1))[:length]
    if len(ids) != length:
        raise ValueError("Cannot construct requested token length")
    return ids


def sync(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def kv_bytes(cache):
    if cache is None:
        return 0
    storages = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for pair in cache
        for t in pair
    }
    return sum(storages.values())


def greedy_probe(model, idx, tokens, use_cache, optimized=False):
    """Match public greedy decoding; separate instrumented prefill/first/decode timing."""
    import torch

    forward_kwargs = {"last_token_only": True} if optimized else {}
    sync(idx.device)
    started = time.perf_counter()
    if use_cache:
        logits, _, cache = model(
            idx[:, -model.block_size :], use_cache=True, **forward_kwargs
        )
    else:
        logits, _ = model(idx[:, -model.block_size :], **forward_kwargs)
        cache = None
    sync(idx.device)
    prefill = time.perf_counter() - started
    live_kv = kv_bytes(cache)
    sample = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    result = torch.cat((idx, sample), dim=1)
    sync(idx.device)
    ttft = time.perf_counter() - started
    del logits
    decode_start = time.perf_counter()
    for _ in range(tokens - 1):
        if use_cache:
            assert cache is not None
            if cache[0][0].size(-2) < model.block_size:
                logits, _, cache = model(
                    sample, past_key_values=cache, use_cache=True, **forward_kwargs
                )
            else:
                logits, _, cache = model(
                    result[:, -model.block_size :], use_cache=True, **forward_kwargs
                )
        else:
            logits, _ = model(result[:, -model.block_size :], **forward_kwargs)
        sample = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        result = torch.cat((result, sample), dim=1)
    sync(idx.device)
    elapsed = time.perf_counter() - decode_start
    return result, {
        "prefill_seconds": prefill,
        "time_to_first_token_seconds": ttft,
        "subsequent_decode_tokens": tokens - 1,
        "subsequent_decode_seconds": elapsed,
        "subsequent_decode_tokens_per_second": (tokens - 1) / elapsed
        if tokens > 1
        else None,
        "live_kv_bytes_after_prefill": live_kv,
    }


def compare_models(reference, candidate, idx, steps, *, atol=1e-4, rtol=1e-4):
    import torch

    from decoderlab.generation import GenerationConfig

    results = []
    for use_cache in (False, True):
        history = idx.clone()
        cache = None
        last_token = None
        comparisons = []
        for step in range(steps):
            expected = reference(history[:, -reference.block_size :])[0][:, -1:, :]
            if use_cache:
                if cache is None or cache[0][0].size(-2) >= candidate.block_size:
                    actual, _, cache = candidate(
                        history[:, -candidate.block_size :],
                        use_cache=True,
                        last_token_only=True,
                    )
                else:
                    actual, _, cache = candidate(
                        last_token,
                        past_key_values=cache,
                        use_cache=True,
                        last_token_only=True,
                    )
            else:
                actual = candidate(
                    history[:, -candidate.block_size :], last_token_only=True
                )[0]
            comparisons.append(
                {
                    "step": step,
                    "max_abs": (actual - expected).abs().max().item(),
                    "logits_close": torch.allclose(
                        actual, expected, atol=atol, rtol=rtol
                    ),
                    "argmax_equal": torch.equal(actual.argmax(-1), expected.argmax(-1)),
                }
            )
            last_token = expected[:, -1, :].argmax(-1, keepdim=True)
            history = torch.cat((history, last_token), dim=1)
        generations = []
        for sampling in (False, True):
            config = GenerationConfig(
                sampling=sampling,
                temperature=0.8 if sampling else 1.0,
                top_k=50 if sampling else None,
                top_p=0.9 if sampling else None,
            )
            torch.manual_seed(42)
            old = reference.generate(idx, steps, config=config, use_cache=use_cache)
            torch.manual_seed(42)
            new = candidate.generate(idx, steps, config=config, use_cache=use_cache)
            generations.append(
                {
                    "sampling": sampling,
                    "ids_equal": torch.equal(old, new),
                    "baseline_ids": old[0, idx.size(1) :].tolist(),
                    "optimized_ids": new[0, idx.size(1) :].tolist(),
                }
            )
        probe, _ = greedy_probe(candidate, idx, steps, use_cache, optimized=True)
        public = candidate.generate(
            idx, steps, config=GenerationConfig(sampling=False), use_cache=use_cache
        )
        results.append(
            {
                "use_cache": use_cache,
                "steps": comparisons,
                "generations": generations,
                "probe_matches_public": torch.equal(probe, public),
            }
        )
    return {
        "cache_modes": results,
        "passed": all(
            all(c["logits_close"] and c["argmax_equal"] for c in r["steps"])
            and all(c["ids_equal"] for c in r["generations"])
            and r["probe_matches_public"]
            for r in results
        ),
    }


def main():
    args = argument_parser().parse_args()
    if not args.run_gpu:
        raise RuntimeError("GPU execution required: --run-gpu required")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    settings, job = request["settings"], request["job"]
    sys.path.insert(0, str(Path(settings["repo"]) / "src"))
    import torch
    from models import make_model

    from decoderlab.checkpoints.io import artifact_paths
    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.generation import GenerationConfig

    path = args.request.with_name("report.json")
    report = {
        "status": "loading",
        "job": job,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
    }
    write_json(path, report)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no CPU substitution")
        torch.cuda.set_device(0)
        config, _, tokenizer, state = load_best_model(settings["checkpoint"], "cpu")
        if config.block_size != 1024:
            raise ValueError("Plan targets final checkpoint context1024")
        cfg, tok = artifact_paths(settings["checkpoint"], state)
        report.update(
            checkpoint_step=state.get("step"),
            gpu=torch.cuda.get_device_name(0),
            artifacts={
                "best.pt": sha256(Path(settings["checkpoint"]) / "best.pt"),
                "config": sha256(cfg),
                "tokenizer": sha256(tok),
            },
        )
        torch.manual_seed(settings["seed"])
        implementation = job.get("implementation", "optimized")
        model = make_model(config, implementation)
        model.load_state_dict(state["model"])
        model = model.to(settings["device"]).eval()
        report.update(status="running", parameters=model.num_parameters())
        write_json(path, report)
        with torch.inference_mode():
            if job["category"] == "correctness":
                reference = make_model(config, "baseline")
                reference.load_state_dict(state["model"])
                reference = reference.to(settings["device"]).eval()
                del state
                report["cases"] = []
                for length in job["prompt_lengths"]:
                    print("Original/optimized parity", length, flush=True)
                    idx = torch.tensor(
                        [prompt_ids(tokenizer, length)], device=settings["device"]
                    )
                    result = compare_models(
                        reference,
                        model,
                        idx,
                        job["new_tokens"],
                        atol=job["atol"],
                        rtol=job["rtol"],
                    )
                    report["cases"].append({"prompt_length": length, **result})
                    write_json(path, report)
                if not all(c["passed"] for c in report["cases"]):
                    raise AssertionError(
                        "Original/optimized parity gate failed; inspect, do not auto-relax tolerances"
                    )
            else:
                del state
                ids = prompt_ids(tokenizer, job["prompt_length"])
                idx = torch.tensor([ids], device=settings["device"])
                report["prompt_sha256"] = hashlib.sha256(
                    json.dumps(ids).encode()
                ).hexdigest()

                def generate():
                    return model.generate(
                        idx,
                        job["new_tokens"],
                        config=GenerationConfig(sampling=False),
                        use_cache=job["use_cache"],
                        eos_token_id=None,
                    )

                for _ in range(job["warmup"]):
                    generate()
                sync(idx.device)
                report["baseline_allocated_bytes"] = torch.cuda.memory_allocated()
                report["trials"] = []
                for trial in range(job["timed_trials"]):
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    result = generate()
                    sync(idx.device)
                    seconds = time.perf_counter() - start
                    report["trials"].append(
                        {
                            "seconds": seconds,
                            "tokens_per_second": job["new_tokens"] / seconds,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                            "generated_ids": result[0, idx.size(1) :].tolist(),
                        }
                    )
                    del result
                    write_json(path, report)
                    print("Timed trial", trial + 1, "completed", flush=True)
                _, report["probe"] = greedy_probe(
                    model,
                    idx,
                    job["new_tokens"],
                    job["use_cache"],
                    optimized=implementation == "optimized",
                )
        report["status"] = "completed"
    except BaseException as exc:
        report.update(
            status="oom" if isinstance(exc, torch.OutOfMemoryError) else "failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        write_json(path, report)


if __name__ == "__main__":
    main()
