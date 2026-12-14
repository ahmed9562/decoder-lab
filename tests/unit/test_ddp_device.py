"""Explicit NCCL device binding without requiring GPUs for unit tests."""

from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

import decoderlab.runtime.distributed as ddp


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, False),
        ("1", True),
        ("0", False),
        ("", False),
        ("true", False),
        ("false", False),
        ("2", False),
    ],
)
def test_cpu_mode_uses_project_environment_variable(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("DECODERLAB_DDP_CPU", raising=False)
    else:
        monkeypatch.setenv("DECODERLAB_DDP_CPU", value)
    assert ddp.is_cpu_ddp() is expected
    names = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    for mask in range(8):
        for index, name in enumerate(names):
            monkeypatch.delenv(name, raising=False)
            if mask & (1 << index):
                monkeypatch.setenv(name, "1")
        assert ddp.is_torchrun_environment() is (mask == 7)


@pytest.mark.parametrize(
    "backend,cpu,cuda,selected",
    [
        ("nccl", False, True, "nccl"),
        ("gloo", False, True, "gloo"),
        (None, True, True, "gloo"),
        (None, False, True, "nccl"),
        (None, False, False, "gloo"),
    ],
)
def test_initialization_binds_device_only_for_nccl(
    monkeypatch, backend, cpu, cuda, selected
):
    monkeypatch.setenv("DECODERLAB_DDP_CPU", "1" if cpu else "0")
    for name, value in {"RANK": "3", "LOCAL_RANK": "1", "WORLD_SIZE": "4"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ddp.dist, "is_available", lambda: True)
    monkeypatch.setattr(ddp.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    events = []
    monkeypatch.setattr(
        ddp, "set_device_for_process", lambda: events.append("set_device")
    )
    init = Mock(side_effect=lambda **kwargs: events.append("init"))
    monkeypatch.setattr(ddp.dist, "init_process_group", init)
    context = ddp.initialize_ddp(backend=backend)
    expected = {"backend": selected, "rank": 3, "world_size": 4}
    if selected == "nccl":
        expected["device_id"] = torch.device("cuda", 1)
    init.assert_called_once_with(**expected)
    assert events == (["set_device", "init"] if selected == "nccl" else ["init"])
    assert context.local_rank == 1
    assert context == ddp.DistributedContext(True, 3, 1, 4)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name)
    assert ddp.initialize_ddp() == ddp.DistributedContext(False, 0, 0, 1)
    assert ddp.get_local_rank() == 0
    for name in ("RANK", "LOCAL_RANK"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    assert ddp.initialize_ddp(backend=selected) == ddp.DistributedContext(True, 0, 0, 1)


@pytest.mark.parametrize(
    "changes,backend,error,match",
    [
        ({"WORLD_SIZE": "0"}, None, ValueError, "at least 1"),
        ({"RANK": "-1"}, None, ValueError, "Invalid distributed rank"),
        ({"RANK": "2"}, None, ValueError, "Invalid distributed rank"),
        ({"LOCAL_RANK": "-1"}, None, ValueError, "non-negative"),
        ({"WORLD_SIZE": "wrong"}, None, ValueError, "must contain an integer"),
        ({}, "nccl", RuntimeError, "CUDA is not available"),
    ],
)
def test_invalid_launch_fails_before_process_group_creation(
    monkeypatch, changes, backend, error, match
):
    for key, value in {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "2",
        **changes,
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(ddp.dist, "is_available", lambda: True)
    monkeypatch.setattr(ddp.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    init = Mock()
    monkeypatch.setattr(ddp.dist, "init_process_group", init)
    with pytest.raises(error, match=match):
        ddp.initialize_ddp(backend=backend)
    init.assert_not_called()


@pytest.mark.parametrize("local", [None, "1"])
def test_existing_process_group_is_reused(monkeypatch, local):
    monkeypatch.setattr(ddp.dist, "is_available", lambda: True)
    monkeypatch.setattr(ddp.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ddp.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(ddp.dist, "get_world_size", lambda: 4)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    if local is not None:
        monkeypatch.setenv("LOCAL_RANK", local)
    init = Mock()
    monkeypatch.setattr(ddp.dist, "init_process_group", init)
    assert ddp.initialize_ddp() == ddp.DistributedContext(
        True, 3, int(local) if local else 3, 4
    )
    init.assert_not_called()


@pytest.mark.parametrize("distributed", [False, True])
def test_collectives_preserve_input_and_normalize_by_world_size(
    monkeypatch, distributed
):
    monkeypatch.setattr(ddp, "is_distributed", lambda: distributed)
    monkeypatch.setattr(ddp.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(ddp.dist, "get_world_size", lambda: 4)
    reduce = Mock(side_effect=lambda tensor, op: tensor.mul_(4))
    destroy = Mock()
    monkeypatch.setattr(ddp.dist, "all_reduce", reduce)
    monkeypatch.setattr(ddp.dist, "destroy_process_group", destroy)
    value = torch.tensor([2.0, 4.0])
    total, mean = ddp.all_reduce_sum(value), ddp.all_reduce_mean(value)
    torch.testing.assert_close(total, value * (4 if distributed else 1))
    torch.testing.assert_close(mean, value)
    torch.testing.assert_close(value, torch.tensor([2.0, 4.0]))
    assert total.data_ptr() != value.data_ptr() and mean.data_ptr() != value.data_ptr()
    assert reduce.call_count == (2 if distributed else 0)
    if distributed:
        assert all(
            call.kwargs == {"op": ddp.dist.ReduceOp.SUM}
            for call in reduce.call_args_list
        )
    assert ddp.get_rank() == (2 if distributed else 0)
    assert ddp.get_world_size() == (4 if distributed else 1)
    assert ddp.is_main_process() is (not distributed)
    ddp.validate_world_size(expected=4 if distributed else 1)
    with pytest.raises(RuntimeError, match="Unexpected distributed world size"):
        ddp.validate_world_size(expected=99)
    ddp.destroy_ddp()
    assert destroy.call_count == int(distributed)


@pytest.mark.parametrize(
    "cpu,cuda,launched,local,expected",
    [
        (True, True, True, "9", "cpu"),
        (False, False, True, "9", "cpu"),
        (False, True, False, "0", "cuda"),
        (False, True, True, "1", "cuda:1"),
        (False, True, True, "2", None),
    ],
)
def test_device_assignment_and_rank_validation_without_cuda_execution(
    monkeypatch, cpu, cuda, launched, local, expected
):
    monkeypatch.setenv("DECODERLAB_DDP_CPU", "1" if cpu else "0")
    monkeypatch.setenv("LOCAL_RANK", local)
    monkeypatch.setattr(ddp, "is_torchrun_environment", lambda: launched)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    setter = Mock()
    monkeypatch.setattr(torch.cuda, "set_device", setter)
    if expected is None:
        with pytest.raises(RuntimeError, match="LOCAL_RANK"):
            ddp.set_device_for_process()
        with pytest.raises(RuntimeError, match="LOCAL_RANK"):
            ddp.validate_cuda_rank()
    else:
        assert ddp.set_device_for_process() == expected
        ddp.validate_cuda_rank()
    assert setter.call_count == int(expected == "cuda:1")
    if expected == "cuda:1":
        setter.assert_called_once_with(1)
    from decoderlab.runtime.device import resolve_device

    assert resolve_device("auto") == ("cuda" if cuda else "cpu")
    assert resolve_device("cpu") == "cpu"
    if cuda:
        assert resolve_device("cuda") == "cuda"
    else:
        with pytest.raises(RuntimeError):
            resolve_device("cuda")
    with pytest.raises(ValueError):
        resolve_device("invalid")
    # Policy only: device descriptors and a recording constructor never allocate
    # CUDA tensors or initialize a real process group.
    from types import SimpleNamespace

    wrapper = Mock(return_value=object())
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", wrapper)
    distributed = ddp.DistributedContext(True, 1, 1, 2)
    for kind in ("cpu", "cuda"):
        model = SimpleNamespace(
            parameters=lambda kind=kind: iter(
                [SimpleNamespace(device=torch.device(kind))]
            )
        )
        assert ddp.wrap_model(cast(Any, model), distributed) is wrapper.return_value
        wrapper.assert_called_with(
            model, **({"device_ids": [1], "output_device": 1} if kind == "cuda" else {})
        )


@pytest.mark.parametrize("backend", ["nccl", "gloo"])
def test_barrier_device_is_explicit_only_for_nccl(monkeypatch, backend):
    monkeypatch.setattr(ddp, "is_distributed", lambda: True)
    monkeypatch.setattr(ddp.dist, "get_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    barrier = Mock()
    monkeypatch.setattr(ddp.dist, "barrier", barrier)
    ddp.barrier()
    barrier.assert_called_once_with(
        **({"device_ids": [1]} if backend == "nccl" else {})
    )


def test_single_process_barrier_is_noop(monkeypatch):
    monkeypatch.setattr(ddp, "is_distributed", lambda: False)
    barrier = Mock()
    monkeypatch.setattr(ddp.dist, "barrier", barrier)
    ddp.barrier()
    barrier.assert_not_called()
