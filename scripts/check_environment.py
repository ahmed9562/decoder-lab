"""Verify the explicitly selected CPU or CUDA backend with a real tensor operation."""

import argparse
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.console_output import cli, human_script, record_exception  # noqa: E402


def probe(torch, device):
    if device == "cuda":
        if torch.version.cuda is None:
            raise RuntimeError(
                "This PyTorch build has no CUDA support. Install a CUDA-enabled "
                "build from https://pytorch.org/get-started/locally/ in this environment."
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Check GPU visibility, NVIDIA driver and "
                "PyTorch build compatibility; CPU fallback is not accepted."
            )
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("GPU: not queried (CPU check)")
    matrix = torch.ones((2, 2), dtype=torch.float32, device=device)
    result = matrix @ matrix
    if result.device.type != device:
        raise RuntimeError(
            f"Requested {device}, but computation returned {result.device}"
        )
    # Reading the scalar also waits for the CUDA computation to finish.
    if result.sum().item() != 8.0:
        raise RuntimeError("Tensor computation returned an unexpected result")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument(
        "--human",
        action="store_true",
        help="Compact output with complete diagnostic logs",
    )
    args = parser.parse_args(argv)
    if args.human:
        return human_script(
            Path(__file__),
            list(sys.argv[1:] if argv is None else argv),
            ROOT,
            f"Environment | {args.device.upper()}",
        )
    print("Python:", sys.executable)
    try:
        torch = import_module("torch")
        print("PyTorch:", torch.__version__)
        print("CUDA build:", torch.version.cuda or "none")
        probe(torch, args.device)
    except (ImportError, OSError, RuntimeError, AssertionError) as error:
        record_exception()
        print(f"FAIL ({args.device}): {error}", file=sys.stderr)
        return 1
    print(f"PASS: {args.device} tensor computation succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli(main, ROOT, "Environment check"))
