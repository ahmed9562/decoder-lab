"""Diagnostic wrapper for the existing throughput probe; package code is unchanged."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os
import runpy
from typing import cast


def main():
    if "--run-gpu" not in sys.argv:
        raise SystemExit("GPU execution required: explicit GPU execution flag required")
    count = int(os.environ.get("DECODERLAB_RESIDENT_BATCHES", "0"))
    if count:
        import hashlib

        import torch

        from decoderlab.data.datasets import TextDataset
        from decoderlab.training import initialization

        original = initialization.create_fresh_context

        def create(*args, **kwargs):
            context = original(*args, **kwargs)
            base = context.train_ds
            size = context.train_config.batch_size
            batches, digest = [], hashlib.sha256()
            for _ in range(count):
                pair = base.get_batch_on_cpu(size)
                for tensor in pair:
                    digest.update(tensor.contiguous().numpy().tobytes())
                batches.append(tuple(tensor.to(context.device) for tensor in pair))
            torch.cuda.synchronize()

            class Resident:
                def __init__(self):
                    self.position = 0

                def __getattr__(self, name):
                    return getattr(base, name)

                def get_batch_on_cpu(self, batch_size):
                    if batch_size != size:
                        raise ValueError(
                            "Resident diagnostic requires fixed microbatch"
                        )
                    pair = batches[self.position % count]
                    self.position += 1
                    return pair

            context.train_ds = cast(TextDataset, Resident())
            print(
                "RESIDENT_DIAGNOSTIC "
                + __import__("json").dumps(
                    {
                        "batches": count,
                        "token_bytes_sha256": digest.hexdigest(),
                        "qualification": "Fixed batches replayed from GPU memory. Excludes loading/transfers; not a model-quality or dataset-coverage experiment.",
                    }
                ),
                flush=True,
            )
            return context

        initialization.create_fresh_context = create
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "shared/performance_probe.py"),
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
