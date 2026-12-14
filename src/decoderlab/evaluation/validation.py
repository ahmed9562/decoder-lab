"Model evaluation."

from __future__ import annotations

import torch

from decoderlab.data.sampling import EpochDataset
from decoderlab.runtime.distributed import all_reduce_sum
from decoderlab.runtime.precision import get_amp_dtype


@torch.inference_mode()
def estimate_loss(
    model: torch.nn.Module,
    train_ds,
    val_ds,
    eval_iters: int,
    batch_size: int,
    device: str,
    *,
    precision: str = "fp32",
) -> dict[str, float]:
    """Estimate training and validation loss."""

    amp_dtype = get_amp_dtype(device, precision=precision)
    was_training = model.training
    model.eval()

    results: dict[str, float] = {}

    for name, dataset in (
        ("train", train_ds),
        ("val", val_ds),
    ):
        # Independent deterministic view: never consume training sampler progress.
        dataset = EpochDataset(
            dataset.shards,
            dataset.block_size,
            shuffle=False,
            rank=dataset.rank,
            world_size=dataset.world_size,
        )
        loss_sum = torch.zeros(
            (),
            device=device,
        )

        loss_count = torch.zeros(
            (),
            device=device,
        )

        for _ in range(eval_iters):
            xb, yb = dataset.get_batch(
                batch_size,
                device,
            )

            with torch.autocast(
                device_type=device.split(":")[0],
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                _, loss = model(xb, yb)

            loss_sum += loss.detach()
            loss_count += 1

        loss_sum = all_reduce_sum(loss_sum)

        loss_count = all_reduce_sum(loss_count)

        results[name] = (loss_sum / loss_count).item()

    model.train(was_training)

    return results
