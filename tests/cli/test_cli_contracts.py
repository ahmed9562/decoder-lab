"""Public commands must be usable without downloads or GPU initialization."""

import importlib
import sys

import pytest

from decoderlab.checkpoints.loading import load_checkpoint


@pytest.mark.parametrize(
    "module",
    [
        "decoderlab.cli.train",
        "decoderlab.cli.resume",
        "decoderlab.cli.demo",
        "decoderlab.cli.generate",
        "decoderlab.cli.evaluate",
        "decoderlab.cli.train_tokenizer",
        "decoderlab.cli.prepare",
        "decoderlab.cli.prepare_hellaswag",
    ],
)
def test_public_help_exits_successfully(module, monkeypatch, capsys):
    import os
    import subprocess
    from pathlib import Path

    monkeypatch.setattr(sys, "argv", [module, "--help"])
    with pytest.raises(SystemExit) as result:
        importlib.import_module(module).main()
    assert result.value.code == 0
    assert "usage:" in capsys.readouterr().out.lower()
    # Calling main directly does not exercise Python's module entry point. A
    # missing __main__ guard otherwise exits zero while doing no work.
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="-1",
            PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"),
        ),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower(), result.stdout + result.stderr


def test_demo_trains_evaluates_generates_and_refuses_overwrite(
    tmp_path, monkeypatch, capsys
):
    from decoderlab.cli.demo import main as demo
    from decoderlab.cli.generate import main as generate

    output = tmp_path / "demo"
    monkeypatch.setattr(sys, "argv", ["decoderlab-demo", "--output-dir", str(output)])
    demo()
    assert (output / "checkpoints/best.pt").is_file()
    _, _, _, state = load_checkpoint(output / "checkpoints", "cpu")
    assert state["tokens_seen"] == 128
    assert state["optimizer_updates"] == 4
    assert "Loaded checkpoint from step" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        demo()
    # Exercise the actual generation parser, including the cache-disable flag.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "decoderlab-generate",
            "--checkpoint",
            str(output / "checkpoints"),
            "--device",
            "cpu",
            "--prompt",
            "Once",
            "--tokens",
            "2",
            "--top-k",
            "3",
            "--temperature",
            "0.8",
            "--no-kv-cache",
        ],
    )
    generate()
    assert "Once" in capsys.readouterr().out


@pytest.mark.parametrize(
    "module,training_free",
    [
        ("decoderlab.generation.service", True),
        ("decoderlab.evaluation.service", True),
        ("decoderlab.api", False),
    ],
)
def test_cold_imports_need_no_optional_data_dependencies_or_runtime_initialization(
    module, training_free
):
    import os
    import subprocess
    from pathlib import Path

    code = """import argparse,importlib,importlib.abc,sys,torch
def forbidden(*args,**kwargs):
    raise AssertionError("Import performed runtime initialization")
torch.cuda._lazy_init=forbidden
argparse.ArgumentParser.parse_args=forbidden
class OptionalGuard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split(".")[0] in {"datasets","pyarrow","matplotlib"}:
            raise AssertionError("Import requires an optional dependency: "+fullname)
sys.meta_path.insert(0,OptionalGuard())
importlib.import_module(sys.argv[1])
assert not torch.cuda.is_initialized()
assert "decoderlab.cli" not in sys.modules
if sys.argv[2]=="True":
    assert not any(name=="decoderlab.training" or name.startswith("decoderlab.training.") for name in sys.modules)
"""
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"),
    )
    result = subprocess.run(
        [sys.executable, "-c", code, module, str(training_free)],
        env=env,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
