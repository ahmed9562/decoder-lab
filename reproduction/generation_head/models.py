"""Load the frozen original model; never replace the installed release module."""

import importlib.util
import json
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

from runner import sha256


def baseline_class():
    path = Path(__file__).with_name("baseline_model.txt")
    metadata = json.loads(path.with_name("BASELINE.json").read_text(encoding="utf-8"))
    if sha256(path) != metadata["baseline_model_sha256"]:
        raise ValueError("Frozen baseline model hash mismatch")
    name = "decoderlab._generation_head_baseline"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, path, loader=SourceFileLoader(name, str(path))
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].DecoderLab


def make_model(config, implementation):
    from decoderlab.model import DecoderLab

    if implementation == "baseline":
        return baseline_class()(config)
    if implementation == "optimized":
        return DecoderLab(config)
    raise ValueError(implementation)
