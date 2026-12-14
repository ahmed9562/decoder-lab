"""Read-only tensor ownership accounting; shared storage is counted once."""

import json
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def tensor_inventory(context, device):
    import torch

    owned = {}
    aliases = []
    categories = {}

    def visit(value, category, name):
        if isinstance(value, torch.Tensor):
            if value.device != torch.device(device):
                return
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr(), storage.nbytes())
            if key in owned:
                aliases.append({"name": name, "shared_with": owned[key]})
                return
            owned[key] = name
            row = categories.setdefault(category, {"storage_bytes": 0, "tensors": []})
            row["storage_bytes"] += storage.nbytes()
            row["tensors"].append(
                {
                    "name": name,
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "storage_bytes": storage.nbytes(),
                }
            )
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, category, f"{name}.{key}")
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                visit(item, category, f"{name}.{index}")

    if context is not None:
        for name, tensor in context.raw_model.named_parameters(remove_duplicate=False):
            visit(tensor, "parameters", name)
        for name, tensor in context.raw_model.named_buffers():
            visit(tensor, "model_buffers", name)
        for name, tensor in context.raw_model.named_parameters():
            visit(tensor.grad, "gradients", name + ".grad")
        for index, state in enumerate(context.optimizer.state.values()):
            for key, tensor in state.items():
                category = (
                    "adam_moments"
                    if key in ("exp_avg", "exp_avg_sq")
                    else "optimizer_other"
                )
                visit(tensor, category, f"optimizer.{index}.{key}")
    total = sum(row["storage_bytes"] for row in categories.values())
    return {
        "unique_owned_storage_bytes": total,
        "categories": categories,
        "aliases": aliases,
    }


def summarize_segments(segments):
    """Pool totals are allocator attribution, not semantic tensor ownership."""
    pools = {}
    for segment in segments:
        pool = str(segment.get("segment_pool_id", "not_exposed"))
        row = pools.setdefault(
            pool,
            {
                "reserved_bytes": 0,
                "active_allocated_bytes": 0,
                "active_awaiting_free_bytes": 0,
                "inactive_bytes": 0,
            },
        )
        row["reserved_bytes"] += segment["total_size"]
        for block in segment.get("blocks", []):
            key = {
                "active_allocated": "active_allocated_bytes",
                "active_awaiting_free": "active_awaiting_free_bytes",
                "inactive": "inactive_bytes",
            }.get(block["state"])
            if key:
                row[key] += block["size"]
    return pools


def snapshot_details(snapshot):
    """Keep large live/transient allocation stacks readable without a visualizer."""
    live = []
    transient = []
    ooms = []
    for segment in snapshot.get("segments", []):
        for block in segment.get("blocks", []):
            if block["state"] == "active_allocated":
                live.append(
                    {
                        "bytes": block["size"],
                        "requested_bytes": block.get("requested_size"),
                        "pool": str(segment.get("segment_pool_id", "not_exposed")),
                        "frames": block.get("frames", []),
                    }
                )
    for device, trace in enumerate(snapshot.get("device_traces", [])):
        for event in trace:
            if event["action"] == "alloc":
                transient.append(
                    {
                        "device": device,
                        "bytes": event["size"],
                        "frames": event.get("frames", []),
                    }
                )
            elif event["action"] == "oom":
                ooms.append({"device": device, **event})
    return {
        "largest_live_blocks": sorted(live, key=lambda row: row["bytes"], reverse=True)[
            :32
        ],
        "largest_alloc_requests_in_retained_history": sorted(
            transient, key=lambda row: row["bytes"], reverse=True
        )[:32],
        "oom_events_in_retained_history": ooms,
        "pools": summarize_segments(snapshot.get("segments", [])),
    }
