"""Experimental evaluator adapter exercised through the real training context."""

import json
import os
import sys
from pathlib import Path


def make_evaluate(mode, batch_size):
    def integrated(self, model, device, *, rank=0, world_size=1, precision="fp32"):
        if precision != "fp32":
            raise ValueError("Frozen integration protocol requires fp32 precision")
        import torch
        from engine import evaluate, metrics

        from decoderlab.runtime.distributed import all_reduce_sum

        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid rank/world_size")
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                local = self.examples[rank::world_size]
                scores = evaluate(
                    model,
                    local,
                    mode=mode,
                    batch_size=batch_size,
                    block_size=self.block_size,
                    device=device,
                )
                result = (
                    metrics(scores, local)
                    if local
                    else {"predictions": [], "normalized_predictions": []}
                )
                counts = torch.tensor(
                    [
                        sum(
                            p == e.label
                            for p, e in zip(result["predictions"], local, strict=True)
                        ),
                        sum(
                            p == e.label
                            for p, e in zip(
                                result["normalized_predictions"], local, strict=True
                            )
                        ),
                        len(local),
                    ],
                    dtype=torch.float64,
                    device=device,
                )
                counts = all_reduce_sum(counts)
                total = int(counts[2].item())
                if not total:
                    raise ValueError("No evaluated examples")
                return {
                    "accuracy": counts[0].item() / total,
                    "accuracy_norm": counts[1].item() / total,
                    "examples": total,
                }
        finally:
            model.train(was_training)

    return integrated


def run_cycle(request, directory):
    settings, job = request["settings"], request["job"]
    sys.path.insert(0, str(Path(settings["repo"]) / "src"))
    import cycle_base
    from runner import sha256

    provenance = {
        "training_config_sha256": sha256(
            Path(settings["repo"]) / "configs/final_run.yaml"
        ),
        "tokenizer_path": None,
        "prepared_shards": settings["train_data"],
        "dataset_manifests": {
            str(p.relative_to(settings["train_data"])): sha256(p)
            for p in Path(settings["train_data"]).rglob("*manifest*.json")
        },
    }
    from decoderlab.checkpoints.io import artifact_paths
    from decoderlab.checkpoints.loading import load_best_model
    from decoderlab.evaluation.hellaswag import HellaSwagEvaluator

    _, _, _, state = load_best_model(settings["checkpoint"], "cpu")
    _, tokenizer = artifact_paths(settings["checkpoint"], state)
    del state
    provenance["tokenizer_path"] = str(tokenizer)
    provenance["tokenizer_sha256"] = sha256(tokenizer)
    original = HellaSwagEvaluator.evaluate
    HellaSwagEvaluator.evaluate = make_evaluate(job["mode"], job["batch_size"])
    sys.argv = [
        "cycle_base.py",
        "--run-gpu",
        "--repo",
        settings["repo"],
        "--config",
        str(Path(settings["repo"]) / "configs/final_run.yaml"),
        "--tokenizer",
        str(tokenizer),
        "--data",
        settings["train_data"],
        "--hellaswag",
        settings["data"],
        "--output",
        str(directory),
        "--hellaswag-batch",
        str(job["batch_size"]),
        "--batch",
        "8",
        "--warmup",
        "2",
        "--steps",
        "3",
    ]
    try:
        cycle_base.main()
    finally:
        HellaSwagEvaluator.evaluate = original
        # Add protocol metadata even after an OOM. Original per-phase diagnostics stay intact.
        for path in [directory / ("rank-" + os.environ.get("RANK", "0") + ".json")]:
            if not path.exists():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(record, dict) and "phases" in record:
                record["job"] = job
                record["integration_inputs"] = provenance
                record["integration_scope"] = (
                    "Disposable fresh random model, configured training/optimizer/AMP/compile, FP32 loss B4x40 and full HellaSwag; no checkpoint writes. Not trained-checkpoint quality."
                )
                path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
