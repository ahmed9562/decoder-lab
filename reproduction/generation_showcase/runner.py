"""Reproducible final-model continuations; dry by default, no downloads."""

import hashlib
import json
import platform
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

PROMPTS = (
    (
        "water_cycle",
        "science",
        "The water cycle describes how water moves between the atmosphere, land, and oceans. Evaporation occurs when",
    ),
    (
        "photosynthesis",
        "science",
        "Plants use sunlight to produce food through a process called photosynthesis. During this process,",
    ),
    (
        "gravity",
        "science",
        "Gravity is the force of attraction between objects with mass. For example,",
    ),
    (
        "printing",
        "history",
        "The invention of the printing press changed the way information spread. Before printed books became common,",
    ),
    (
        "learning",
        "education",
        "Learning a new skill requires practice and feedback. One useful approach is to",
    ),
    (
        "libraries",
        "expository",
        "Public libraries provide access to books and information. They also play an important role in education because",
    ),
)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def plan(repo, checkpoint, output, *, max_new_tokens=128):
    if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 256:
        raise ValueError("Use 1-256 new tokens for these short continuations")
    jobs = []
    for name, category, prompt in PROMPTS:
        for mode, seed in (("greedy", 42), ("sample", 42), ("sample", 123)):
            jobs.append(
                {
                    "id": f"{name}-{mode}-{seed}",
                    "category": category,
                    "prompt": prompt,
                    "seed": seed,
                    "sampling": mode == "sample",
                    "temperature": 0.8 if mode == "sample" else 1.0,
                    "top_k": 50 if mode == "sample" else None,
                    "top_p": 0.9 if mode == "sample" else None,
                    "repetition_penalty": 1.0,
                    "use_cache": True,
                    "eos_token_id": None,
                    "max_new_tokens": max_new_tokens,
                }
            )
    return {
        "repo": str(Path(repo).resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "output": str(Path(output).resolve()),
        "device": "cuda:0",
        "precision": "float32; no autocast",
        "compile": False,
        "jobs": jobs,
        "inputs": "local best.pt plus matching config/tokenizer sidecars; no dataset",
        "outputs": "manifest.json, all_samples.json, all_samples.md, reports ZIP",
        "scope": "qualitative completions, not factuality scores or inference benchmarks",
    }


def describe(value):
    print(json.dumps(value, indent=2), flush=True)
    print(
        "18 jobs: six prompts, greedy plus two sampled seeds. One GPU; no DDP.",
        flush=True,
    )
    print(
        "No EOS stop: generate the fixed token budget; truncation may end mid-sentence.",
        flush=True,
    )
    print(
        "All outputs retained. No automatic quality ranking or sample selection.",
        flush=True,
    )


def render_samples(output):
    output = Path(output)
    path = output / "all_samples.json"
    if not path.exists():
        return
    records = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "# Recorded model continuations",
        "",
        "Unedited outputs; factual accuracy is not verified.",
        "",
    ]
    for row in records:
        lines += [
            f"## {row['id']}",
            "",
            f"Status: {row['status']}.",
            "",
            "Prompt:",
            "",
            row["prompt"],
            "",
        ]
        if row["status"] == "completed":
            lines += ["Continuation:", "", "````text", row["continuation"], "````", ""]
        else:
            lines += [row.get("error", "Incomplete"), ""]
    (output / "all_samples.md").write_text("\n".join(lines), encoding="utf-8")


def archive(output):
    output = Path(output)
    target = output.with_name(output.name + "-reports.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.glob("*")):
            if path.is_file():
                bundle.write(path, path.name)
    return target


def run(value, *, run_gpu=False):
    if not run_gpu:
        return {"status": "dry_plan", "plan": value}
    expected = plan(
        value["repo"],
        value["checkpoint"],
        value["output"],
        max_new_tokens=value["jobs"][0]["max_new_tokens"],
    )
    if expected != value:
        raise ValueError("Settings changed; regenerate and review the plan")
    import sys

    sys.path.insert(0, str(Path(value["repo"]) / "src"))
    import torch

    from decoderlab.checkpoints.io import artifact_paths
    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.generation import GenerationConfig
    from decoderlab.model import DecoderLab

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required when execution enabled; dry plan works without it"
        )
    output, checkpoint = Path(value["output"]), Path(value["checkpoint"])
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    if (
        checkpoint == output
        or checkpoint in output.parents
        or output in checkpoint.parents
    ):
        raise ValueError("Output must not overlap checkpoint directory")
    config, _, tokenizer, state = load_best_model(checkpoint, "cpu")
    encoded = {job["id"]: tokenizer.encode(job["prompt"]) for job in value["jobs"]}
    if any(
        not ids or len(ids) + value["jobs"][0]["max_new_tokens"] > config.block_size
        for ids in encoded.values()
    ):
        raise ValueError("Prompt and continuation must fit the trained context")
    config_path, tokenizer_path = artifact_paths(checkpoint, state)
    output.mkdir(parents=True)
    manifest = {
        "status": "loading",
        "plan": value,
        "checkpoint_step": state.get("step"),
        "model_config": asdict(config),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "artifact_sha256": {
            "best.pt": digest(checkpoint / "best.pt"),
            "config": digest(config_path),
            "tokenizer": digest(tokenizer_path),
        },
        "source_sha256": {
            str(p.relative_to(Path(value["repo"]))): digest(p)
            for p in sorted((Path(value["repo"]) / "src/decoderlab").rglob("*.py"))
        },
        "runner_sha256": digest(__file__),
        "reproducibility": "Seeds and environment recorded; bitwise cross-hardware reproducibility is not guaranteed",
    }
    write_json(output / "manifest.json", manifest)
    rows = []
    try:
        model = DecoderLab(config)
        model.load_state_dict(state["model"])
        model = model.to(value["device"]).eval()
        del state
        manifest["parameters"] = model.num_parameters()
        manifest["status"] = "running"
        write_json(output / "manifest.json", manifest)
        for job in value["jobs"]:
            print("Running", job["id"], flush=True)
            row = {**job, "status": "running"}
            rows.append(row)
            write_json(output / "all_samples.json", rows)
            try:
                torch.manual_seed(job["seed"])
                torch.cuda.manual_seed_all(job["seed"])
                idx = torch.tensor(
                    [encoded[job["id"]]], device=value["device"], dtype=torch.long
                )
                decoding = GenerationConfig(
                    **{
                        k: job[k]
                        for k in (
                            "sampling",
                            "temperature",
                            "top_k",
                            "top_p",
                            "repetition_penalty",
                        )
                    }
                )
                started = time.monotonic()
                with torch.inference_mode():
                    generated = model.generate(
                        idx,
                        max_new_tokens=job["max_new_tokens"],
                        config=decoding,
                        use_cache=True,
                        eos_token_id=None,
                    )
                ids = generated[0].tolist()
                prefix = encoded[job["id"]]
                row.update(
                    status="completed",
                    prompt_token_ids=prefix,
                    generated_token_ids=ids[len(prefix) :],
                    full_text=tokenizer.decode(ids),
                    continuation=tokenizer.decode(ids[len(prefix) :]),
                    decoding=asdict(decoding),
                    elapsed_seconds=time.monotonic() - started,
                )
            except Exception as exc:  # noqa: BLE001 - Record failed samples and preserve the remaining plan.
                row.update(
                    status="oom"
                    if isinstance(exc, torch.OutOfMemoryError)
                    else "failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
                if isinstance(exc, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
            finally:
                write_json(output / "all_samples.json", rows)
                render_samples(output)
            print(job["id"], row["status"], flush=True)
        manifest["status"] = (
            "completed"
            if all(r["status"] == "completed" for r in rows)
            else "completed_with_failures"
        )
    except BaseException as exc:
        manifest.update(
            status="interrupted_or_failed", error=f"{type(exc).__name__}: {exc}"
        )
        raise
    finally:
        write_json(output / "manifest.json", manifest)
        render_samples(output)
    return manifest
