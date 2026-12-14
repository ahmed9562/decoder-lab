import importlib.util
import json
from pathlib import Path

import pytest


def compare_module():
    path = Path(__file__).resolve().parents[2] / "scripts/compare_tokenizers.py"
    spec = importlib.util.spec_from_file_location("compare_tokenizers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formatting_is_not_semantic_difference(tmp_path):
    module = compare_module()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text('{"type":"char","chars":["a","b"]}')
    b.write_text(json.dumps({"chars": ["a", "b"], "type": "char"}, indent=2))
    result = module.compare(a, b, ["ab", ""])
    assert not result["byte_identical"]
    assert result["semantic_identical"] and result["behavior_equal_on_samples"]


def test_vocabulary_id_swap_is_detected(tmp_path):
    module = compare_module()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for path, chars in ((a, ["a", "b"]), (b, ["b", "a"])):
        path.write_text(json.dumps({"type": "char", "chars": chars}))
    result = module.compare(a, b, ["ab"])
    assert not result["semantic_identical"] and not result["behavior_equal_on_samples"]


def test_agreeing_samples_do_not_prove_identity(tmp_path):
    module = compare_module()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for path, chars in ((a, ["a", "b"]), (b, ["a", "c"])):
        path.write_text(json.dumps({"type": "char", "chars": chars}))
    result = module.compare(a, b, ["a"])
    assert result["behavior_equal_on_samples"] and not result["semantic_identical"]
    assert module.compare(a, b, ["z"])["sample_errors"]
    with pytest.raises(ValueError):
        module.compare(a, b, [])


def test_cli_refuses_overwriting_report(tmp_path, monkeypatch):
    module = compare_module()
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"type": "char", "chars": ["a"]}))
    output = tmp_path / "report.json"
    output.write_text("preserve")
    monkeypatch.setattr(
        "sys.argv", ["compare", str(a), str(a), "--output", str(output)]
    )
    with pytest.raises(FileExistsError):
        module.main()
    assert output.read_text() == "preserve"


def test_bpe_processing_difference_is_detected(tmp_path):
    from decoderlab.tokenizer import FastBPETokenizer

    module = compare_module()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    FastBPETokenizer.from_iterator(["Ab ab Hello hello world"] * 5, vocab_size=48).save(
        a
    )
    payload = json.loads(a.read_text(encoding="utf-8"))
    payload["tokenizer"]["normalizer"] = {"type": "Lowercase"}
    b.write_text(json.dumps(payload), encoding="utf-8")
    result = module.compare(a, b, ["Hello"])
    assert not result["semantic_identical"] and not result["behavior_equal_on_samples"]
