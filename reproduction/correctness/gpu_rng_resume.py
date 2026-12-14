"""GPU ONLY: two-rank tiny dropout/AMP checkpoint continuation check.

Uses generated local tokens, never the final checkpoint as an output.
Invoke via torchrun with two GPUs and explicit --run-gpu.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import os
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("GPU execution required: explicit --run-gpu required")
    if os.environ.get("DECODERLAB_DDP_CPU") == "1":
        parser.error("Unset DECODERLAB_DDP_CPU for the selected GPU check")
    from reproduction.correctness.gpu_checks import safe_output

    output = safe_output(args.output, ROOT / "runs/checkpoint10B")
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import torch
    import torch.distributed as dist

    from decoderlab.config import GPTConfig, ResumeConfig, TrainConfig
    from decoderlab.runtime.distributed import barrier, destroy_ddp, initialize_ddp
    from decoderlab.tokenizer import CharTokenizer
    from decoderlab.training.checkpoint import save_training_checkpoint
    from decoderlab.training.initialization import create_fresh_context
    from decoderlab.training.logger import NullTrainingLogger
    from decoderlab.training.resume import create_resume_context
    from decoderlab.training.step import training_step

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA environment is required")
    distributed = initialize_ddp(backend="nccl")
    if distributed.world_size != 2:
        raise ValueError("Use torchrun --nproc_per_node=2")
    rank = distributed.rank
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        CharTokenizer(list("abcd")).save(output / "tokenizer.json")
        for split in ("train", "validation"):
            path = output / "data" / split
            path.mkdir(parents=True)
            (np.arange(1025, dtype=np.uint16) % 4).tofile(path / "tokens.bin")
    barrier()
    result = {"rank": rank, "classification": "Measured GPU result", "passed": False}
    try:
        config = TrainConfig(
            tokenizer_path=str(output / "tokenizer.json"),
            tokens_path=str(output / "data"),
            out_dir=str(output / "checkpoint"),
            device="cuda",
            train_tokens=512,
            batch_size=2,
            gradient_accumulation_steps=2,
            compile=False,
            profile_performance=False,
        )
        model = GPTConfig(
            vocab_size=4, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.2
        )
        context = create_fresh_context(model, config, distributed)
        training_step(context)
        context.advance_step()
        save_training_checkpoint(context, NullTrainingLogger())
        expected_loss = training_step(context).detach().cpu()
        context.advance_step()
        expected = {
            name: t.detach().cpu().clone()
            for name, t in context.raw_model.state_dict().items()
        }
        resumed = create_resume_context(
            ResumeConfig(
                checkpoint_dir=str(output / "checkpoint"),
                device="cuda",
                train_tokens=512,
            ),
            distributed,
        )
        actual_loss = training_step(resumed).detach().cpu()
        resumed.advance_step()
        differences = {
            name: float(
                (tensor - resumed.raw_model.state_dict()[name].detach().cpu())
                .abs()
                .max()
            )
            for name, tensor in expected.items()
        }
        result.update(
            loss_equal=bool(torch.equal(expected_loss, actual_loss)),
            max_weight_difference=max(differences.values()),
            optimizer_updates=resumed.state.optimizer_updates,
            skipped_updates=resumed.state.skipped_updates,
            tokens_equal=context.tokens_seen == resumed.tokens_seen,
            sampler_equal=context.train_ds.state_dict()
            == resumed.train_ds.state_dict(),
        )
        result["passed"] = (
            result["loss_equal"]
            and result["max_weight_difference"] == 0
            and result["tokens_equal"]
            and result["sampler_equal"]
        )
        all_results: list[Any] = [None] * 2
        dist.all_gather_object(all_results, result)
        (output / f"rank-{rank}.json").write_text(json.dumps(result, indent=2))
        if not all(r["passed"] for r in all_results):
            raise AssertionError(
                "Distributed continuation mismatch; inspect both rank reports"
            )
    finally:
        destroy_ddp()


if __name__ == "__main__":
    main()
