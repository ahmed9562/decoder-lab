"""Install one distribution in a clean venv and exercise it outside the source tree."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import subprocess
import venv


def probe(work):
    """Runs only inside the installed environment, without pytest or source imports."""
    import math
    from importlib.metadata import distribution

    import torch

    import decoderlab
    from decoderlab.api import (
        FastBPETokenizer,
        GPTConfig,
        ResumeConfig,
        TrainConfig,
        evaluate_checkpoint,
        generate,
        prepare_data,
        train,
        train_tokenizer,
    )
    from decoderlab.checkpoints.loading import load_checkpoint

    assert (
        Path(decoderlab.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    )
    assert sys.prefix != sys.base_prefix
    assert torch.version.cuda is None
    torch.set_num_threads(1)

    def forbid_cuda():
        raise AssertionError("Installed smoke attempted CUDA initialization")

    torch.cuda._lazy_init = forbid_cuda
    commands = []
    scripts = Path(sys.executable).parent
    for entry in distribution("decoder-lab").entry_points:
        if entry.group == "console_scripts":
            executable = scripts / (entry.name + (".exe" if os.name == "nt" else ""))
            subprocess.run([str(executable), "--help"], check=True, timeout=60)
            commands.append(entry.name)
    assert len(commands) == 7
    corpus = work / "corpus.txt"
    corpus.write_text("Once upon a time a robot read a story.\n" * 20, encoding="utf-8")
    tokenizer_path = work / "tokenizer.json"
    train_tokenizer(tokenizer_path, 96, "sample-10BT", None, None, corpus)
    tokenizer = FastBPETokenizer.load(tokenizer_path)
    assert tokenizer.decode(tokenizer.encode("Once upon a time")) == "Once upon a time"
    data = work / "data"
    prepare_data(tokenizer_path, data, input_path=corpus, validation_every=4)
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(work / "checkpoint"),
        device="cpu",
        compile=False,
        batch_size=2,
        gradient_accumulation_steps=1,
        train_tokens=32,
        eval_tokens=32,
        checkpoint_tokens=32,
        eval_iters=1,
    )
    config.lr_scheduler.warmup_tokens = 0
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=16, n_embd=16, n_head=2, n_layer=1
    )
    history = train(model, config)
    assert history["tokens"][-1] == 32
    scores = evaluate_checkpoint(config.out_dir, device="cpu", eval_iters=1)
    assert scores and all(math.isfinite(value) for value in scores.values())
    assert generate(config.out_dir, "Once", 2, device="cpu").startswith("Once")
    train(
        resume_config=ResumeConfig(
            checkpoint_dir=config.out_dir, device="cpu", train_tokens=64
        )
    )
    _, _, _, state = load_checkpoint(config.out_dir, "cpu")
    assert state["tokens_seen"] == 64
    assert not torch.cuda.is_initialized()
    return {
        "status": "passed",
        "commands": sorted(commands),
        "python": sys.version,
        "torch": torch.__version__,
        "package_path": str(decoderlab.__file__),
        "resumed_tokens": 64,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    work, report = args.work.resolve(), args.report.resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    try:
        if args.probe:
            result = probe(work)
            report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            return
        if args.artifact is None or not args.artifact.is_file():
            parser.error(
                "--artifact must name an existing wheel or source distribution"
            )
        if work.exists():
            parser.error(
                "--work must be a new directory (one clean environment per artifact)"
            )
        work.mkdir(parents=True)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.update(
            CUDA_VISIBLE_DEVICES="-1",
            DECODERLAB_DDP_CPU="1",
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        venv.EnvBuilder(with_pip=True).create(work / "venv")
        python = (
            work / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        for command in (
            [
                str(python),
                "-m",
                "pip",
                "install",
                "torch>=2.4",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            ],
            [str(python), "-m", "pip", "install", str(args.artifact.resolve())],
            [str(python), "-m", "pip", "check"],
        ):
            subprocess.run(command, cwd=work, env=env, check=True, timeout=600)
        # Copy the probe outside the checkout: its parent cannot expose source packages.
        script = work / "probe.py"
        script.write_bytes(Path(__file__).read_bytes())
        subprocess.run(
            [
                str(python),
                str(script),
                "--probe",
                "--work",
                str(work),
                "--report",
                str(report),
            ],
            cwd=work,
            env=env,
            check=True,
            timeout=180,
        )
    except Exception as error:
        report.write_text(
            json.dumps({"status": "failed", "error": str(error)}, indent=2) + "\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
