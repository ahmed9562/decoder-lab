"""Deterministic public-checkpoint comparison plan; no imports with side effects."""

from pathlib import Path

HARNESS_COMMIT = "d6de81643928d653435c431bae19945d41d32520"
MODELS = (
    ("decoderlab", None),
    ("gpt2", "openai-community/gpt2"),
    ("gpt2-muon", "muteptr/gpt2-muon-124m"),
    ("taby-mm", "ravit21/taby-mm"),
    ("smollm2", "HuggingFaceTB/SmolLM2-135M"),
    ("pythia", "EleutherAI/pythia-160m"),
    ("opt", "facebook/opt-125m"),
    ("gpt-neo", "EleutherAI/gpt-neo-125m"),
)


PINNED_REVISIONS = {
    "gpt-neo": "21def0189f5705e2521767faed922f1f15e7d7db",
    "opt": "27dcfa74d334bc871f3234de431e71c6eeba5dd6",
    "gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "gpt2-muon": "19c56260eee4d2e0ca005cc0adc229ca617d2e8e",
    "taby-mm": "cc034f37113dce79e2900561ec8ab0b3ef6ecede",
    "smollm2": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "pythia": "50f5173d932e8e61f858120bcb800b97af589f46",
}


def plan(
    repo,
    checkpoint,
    resources,
    output,
    *,
    total_seconds=14400,
    models=None,
    batch_size=1,
    part="quality",
    quality_output=None,
    diagnostic_examples=128,
):
    if total_seconds < 1800:
        raise ValueError("Budget must be at least 1800 seconds")
    if part not in {"quality", "diagnostics"} or diagnostic_examples < 16:
        raise ValueError("Choose quality/diagnostics and >=16 diagnostic examples")
    if part == "quality" and batch_size != 1:
        raise ValueError("Publication quality runs require batch_size=1")
    if part == "diagnostics" and quality_output is None:
        raise ValueError("Diagnostics requires Part 1 quality_output")
    if batch_size not in (1, 4):
        raise ValueError("Use batch_size 1 or 4")
    selected = list(models) if models is not None else [name for name, _ in MODELS]
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(name not in dict(MODELS) for name in selected)
    ):
        raise ValueError("Select unique known model names")
    paths = {
        k: str(Path(v).resolve())
        for k, v in {
            "repo": repo,
            "checkpoint": checkpoint,
            "resources": resources,
            "output": output,
        }.items()
    }
    for key in ("repo", "checkpoint", "resources"):
        a, b = Path(paths[key]), Path(paths["output"])
        if a == b or a in b.parents or b in a.parents:
            raise ValueError("Output must be separate from every input")
    value = {
        "settings": {
            **paths,
            "total_seconds": total_seconds,
            "models": selected,
            "harness_commit": HARNESS_COMMIT,
            "context": 1024,
            "batch_size": batch_size,
            "part": part,
            "quality_output": str(Path(quality_output).resolve())
            if quality_output
            else None,
            "diagnostic_examples": diagnostic_examples,
            "precision": "float32",
            "fewshot": 0,
            "gate_examples": 16,
            "bootstrap_repetitions": 10000,
            "seed": 42,
        },
        "setup": [
            "Install pinned harness + Transformers dependencies without replacing installed PyTorch",
            "Download/lock seven base-model and tokenizer snapshots; no trust_remote_code",
            "Download/lock Rowan/hellaswag validation; export 10042 labeled records",
            "Record resource hashes and package versions; incomplete resources remain explicit",
        ],
        "jobs": [
            {
                "id": "cpu-adapter",
                "case": "cpu",
                "model": "decoderlab",
                "device": "cpu",
                "cap_seconds": 180,
                "purpose": "Tiny CPU native model wrapped for actual HFLM; tokenizer and logits/likelihood parity",
            },
            *[
                j
                for name, hub in MODELS
                if name in selected
                for j in (
                    {
                        "id": name + "-gate",
                        "case": "gate",
                        "model": name,
                        "hub": hub,
                        "device": "cuda:0",
                        "cap_seconds": 900,
                        "purpose": "16 examples: actual HFLM versus independent forward/gather likelihoods; audit boundary/overflow policy",
                    },
                    {
                        "id": name + "-full",
                        "case": "full",
                        "model": name,
                        "hub": hub,
                        "device": "cuda:0",
                        "cap_seconds": 1800,
                        "requires": name + "-gate completed and cpu-adapter completed",
                        "purpose": "Full 10042 examples, native tokenizer, no BOS/chat, FP32, max context1024; export per-question results",
                    },
                )
            ],
        ],
    }

    if part == "diagnostics":
        value["jobs"] = [
            value["jobs"][0],
            *[
                {
                    "id": name + "-diagnostics",
                    "case": "diagnostics",
                    "model": name,
                    "hub": hub,
                    "device": "cuda:0",
                    "cap_seconds": 1200,
                    "purpose": "Matched B4 captured-logit scoring checks; same-subset B1/B4 likelihood and answer changes; conditional padding/FP64 postprocessing checks",
                    "requires": "This model's Part 1 gate/full completed with matching source/resources/protocol",
                    "conditional_phases": "Up to 8 highest-discrepancy candidates if |LL B1-B4|>0.001 or any raw/normalized answer changes",
                }
                for name, hub in MODELS
                if name in selected
            ],
        ]
    if part == "diagnostics":
        q, p = (
            Path(value["settings"]["quality_output"]),
            Path(value["settings"]["output"]),
        )
        if q == p or q in p.parents or p in q.parents:
            raise ValueError("Part 1 and Part 2 outputs must be disjoint")
    return value
