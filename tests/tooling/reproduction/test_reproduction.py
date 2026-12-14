"""Source-only packaging, dry plans and bounded CPU numerical regressions."""

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load(path):
    spec = importlib.util.spec_from_file_location("reproduction_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def child(study, code):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONIOENCODING="utf-8",
        OMP_NUM_THREADS="1",
    )
    prefix = (
        f"import sys; sys.path[:0] = {[str(ROOT / 'reproduction' / study), str(ROOT / 'src')]!r}\n"
        "import torch\n"
        "def forbid(): raise AssertionError('Unexpected CUDA initialization')\n"
        "torch.cuda._lazy_init = forbid\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", prefix + code],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", [p.name for p in (ROOT / "notebooks").glob("*.ipynb")])
def test_notebook_code_parses_and_defaults_to_dry_run(name):
    value = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    text = ""
    for cell in value["cells"]:
        source = "".join(cell["source"])
        text += source
        if cell["cell_type"] == "code":
            ast.parse(source)
    assert "RUN_GPU = False" in text or "RUN_PART1_GPU = False" in text


@pytest.mark.parametrize(
    "study,expression,count",
    [
        ("native_architecture", "r.plan(base/'repo', base/'output')", 16),
        ("positive_combination", "r.plan(base/'repo', base/'output')", 16),
        (
            "generation_showcase",
            "r.plan(base/'repo', base/'checkpoint', base/'output')",
            18,
        ),
        (
            "generation_head",
            "r.plan(base/'repo', base/'checkpoint', base/'output')",
            37,
        ),
        (
            "hellaswag_publication",
            "r.plan(base/'repo', base/'checkpoint', base/'data', base/'output', train_data=base/'shards')",
            26,
        ),
        (
            "model_comparison_study",
            "r.plan(base/'repo', base/'checkpoint', base/'resources', base/'output')",
            17,
        ),
    ],
)
def test_final_study_dry_plans(study, expression, count, tmp_path):
    module = (
        "run" if study in {"native_architecture", "positive_combination"} else "runner"
    )
    child(
        study,
        f"""
from pathlib import Path
import {module} as r
base = Path({str(tmp_path)!r})
value = {expression}
assert len(value['jobs']) == {count}
assert r.run(value, run_gpu=False)['status'] == 'dry_plan'
assert not (base/'output').exists()
assert not torch.cuda.is_initialized()
""",
    )


def test_frozen_generation_baseline_and_boundaries():
    child(
        "generation_head",
        """
import models, worker
from decoderlab.config import GPTConfig
torch.set_num_threads(1)
config = GPTConfig(37, 16, 24, 3, 2, 0.0)
torch.manual_seed(42)
a = models.make_model(config, 'baseline').double().eval()
b = models.make_model(config, 'optimized').double().eval()
b.load_state_dict(a.state_dict())
for length in (3, 14, 18):
    x = torch.arange(length).remainder(37).reshape(1,-1)
    with torch.inference_mode():
        assert worker.compare_models(a,b,x,5,atol=1e-10,rtol=1e-9)['passed']
x = torch.tensor([[1,2,3,4]])
y = torch.tensor([[2,3,4,5]])
la, loss_a = a(x,y)
lb, loss_b = b(x,y)
torch.testing.assert_close(la,lb,atol=0,rtol=0)
loss_a.backward(); loss_b.backward()
for p,q in zip(a.parameters(),b.parameters(),strict=True):
    torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)
""",
    )


def test_frozen_evaluator_variants_and_integration_control():
    child(
        "hellaswag_publication",
        """
import engine, integration
from decoderlab.config import GPTConfig
from decoderlab.model import DecoderLab
from decoderlab.runtime.distributed import all_reduce_sum
assert engine.baseline_module().all_reduce_sum is all_reduce_sum
torch.set_num_threads(1)
torch.manual_seed(42)
model = DecoderLab(GPTConfig(37,32,24,3,2,0.0)).eval()
Example = engine.baseline_module().Example
def ids(n,offset=0): return tuple((i+offset)%37 for i in range(n))
examples = [Example(ids(context),tuple(ids(n,i) for i,n in enumerate(lengths)),tuple(2*n for n in lengths),label)
 for context,lengths,label in [(3,(1,4,19,7),0),(15,(1,2,4,8),1),(18,(1,3,8,22),2)]]
baseline = engine.evaluate(model,examples,mode='baseline',block_size=16)
for mode,batch in [('selected',4),('pooled',7),('bucketed',16)]:
    scores = engine.evaluate(model,examples,mode=mode,batch_size=batch,block_size=16)
    assert engine.compare(scores,baseline,examples,atol=0.0001)['passed']
class E:
    block_size=16
    def __init__(self): self.examples=examples
for mode in ('baseline','selected','bucketed'):
    model.train()
    with torch.inference_mode():
        result = integration.make_evaluate(mode,4)(E(),model,'cpu')
    expected=engine.metrics(baseline,examples)
    assert result['accuracy'] == sum(p==e.label for p,e in zip(expected['predictions'],examples,strict=True))/len(examples)
    assert model.training
""",
    )


def test_external_setup_rejects_wrong_source_and_preserves_destination(tmp_path):
    module = load(ROOT / "reproduction/setup_external.py")
    source = tmp_path / "original.py"
    source.write_text("untrusted", encoding="utf-8")
    (tmp_path / "EXTERNAL_SOURCE.json").write_text(
        json.dumps({"source_sha256": "wrong"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        module.prepare(tmp_path, source=source)
    assert not (tmp_path / "external_model.py").exists()


def test_external_extraction_preserves_line_endings_without_top_level_execution():
    module = load(ROOT / "reproduction/setup_external.py")
    source = "raise RuntimeError('must never execute')\n"
    source += "\n".join(
        f"class {name}:\n    pass\n"
        for name in ("CausalSelfAttention", "MLP", "Block", "GPTConfig")
    )
    source += "class GPT:\n    def __init__(self): pass\n    def _init_weights(self): pass\n    def forward(self): pass\n"
    result = module.extract(source)
    assert b"\r\n" in result
    assert b"\n" not in result.replace(b"\r\n", b"")
    assert b"must never execute" not in result
    ast.parse(result)


@pytest.mark.parametrize("name", [p.name for p in (ROOT / "notebooks").glob("*.ipynb")])
def test_notebook_full_dry_execution_without_downloads_or_cuda(name, tmp_path):
    script = """
import ast, json
from pathlib import Path
"""
    script += f"notebook = json.loads(Path({str(ROOT / 'notebooks' / name)!r}).read_text(encoding='utf-8'))\n"
    script += f"repo = {str(ROOT)!r}\n"
    script += """
class Configure(ast.NodeTransformer):
    def visit_Assign(self,node):
        self.generic_visit(node)
        if any(isinstance(t,ast.Name) and t.id=='REPO' for t in node.targets):
            node.value=ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(repo)],keywords=[])
        return node
scope={}
for cell in notebook['cells']:
    if cell['cell_type']=='code':
        tree=ast.fix_missing_locations(Configure().visit(ast.parse(''.join(cell['source']))))
        exec(compile(tree,'notebook-dry','exec'),scope)
assert not torch.cuda.is_initialized()
"""
    # Fresh process/module namespace per notebook avoids runner-name collisions.
    child("generation_showcase", script)


def test_reproduction_index_and_frozen_digests():
    value = json.loads(
        (ROOT / "reproduction/manifest.json").read_text(encoding="utf-8")
    )
    assert value["studies"]
    notebooks = [study["notebook"] for study in value["studies"]]
    assert len(notebooks) == len(set(notebooks))
    for study in value["studies"]:
        assert (ROOT / study["notebook"]).is_file()
    for name in value["files"]:
        assert (ROOT / name).is_file()
        assert "external_model.py" not in name
    for study, filename, key in [
        ("generation_head", "baseline_model.txt", "baseline_model_sha256"),
        ("hellaswag_publication", "baseline_hellaswag.txt", "baseline_sha256"),
    ]:
        path = ROOT / "reproduction" / study
        expected = json.loads((path / "BASELINE.json").read_text(encoding="utf-8"))[key]
        assert hashlib.sha256((path / filename).read_bytes()).hexdigest() == expected


def test_bundle_is_complete_repeatable_and_excludes_local_artifacts(
    tmp_path, monkeypatch
):
    module = load(ROOT / "scripts/packaging/build_reproduction_bundle.py")
    a = module.build(ROOT, tmp_path / "a.zip")
    b = module.build(ROOT, tmp_path / "b.zip")
    assert a.read_bytes() == b.read_bytes()
    names = module.verify(a)
    assert "decoder-lab/docs/REPRODUCING.md" in names
    assert "decoder-lab/.github/workflows/cpu-tests.yml" in names
    assert "decoder-lab/.github/actions/setup-cpu/action.yml" in names
    assert "decoder-lab/reproduction/model_comparison_study/worker.py" in names
    # The bundle must carry the complete relocated tooling dependency chain.
    for folder in (
        "scripts/testing",
        "scripts/mutation",
        "scripts/packaging",
        "scripts/plotting",
        "reproduction/analysis",
        "reproduction/shared",
        "reproduction/correctness",
        "reproduction/performance",
        "reproduction/gpu_balance",
    ):
        for source in (ROOT / folder).glob("*.py"):
            assert "decoder-lab/" + source.relative_to(ROOT).as_posix() in names
    assert "decoder-lab/configs/mutation.json" in names
    assert "decoder-lab/configs/dev_tools.json" in names
    assert "decoder-lab/schemas/config.schema.json" in names
    with zipfile.ZipFile(a) as archive:
        settings = json.loads(archive.read("decoder-lab/.vscode/settings.json"))
        extensions = json.loads(archive.read("decoder-lab/.vscode/extensions.json"))
        assert "redhat.vscode-yaml" in extensions["recommendations"]
        for schema_path, pattern in settings["yaml.schemas"].items():
            assert "decoder-lab/" + schema_path.removeprefix("./") in names
            assert any(
                Path(name.removeprefix("decoder-lab/")).match(pattern) for name in names
            )
    assert "decoder-lab/scripts/mutation_scope.json" not in names
    assert not any(name.endswith((".pt", ".bin", ".safetensors")) for name in names)
    assert not any(
        part in name.split("/")
        for name in names
        for part in ("internal-docs", "node_modules", "__pycache__", "dist", "venv")
    )
    with pytest.raises(FileExistsError):
        module.build(ROOT, a)
    a.write_bytes(b"old bundle")
    module.build(ROOT, a, overwrite=True)
    assert a.read_bytes() == b.read_bytes()
    preserved = a.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(
            module, "selected_files", lambda root: [(tmp_path / "missing", "missing")]
        )
        with pytest.raises(FileNotFoundError):
            module.build(ROOT, a, overwrite=True)
    assert a.read_bytes() == preserved


def test_bundle_rejects_unmanifested_and_corrupt_payloads(tmp_path):
    module = load(ROOT / "scripts/packaging/build_reproduction_bundle.py")
    path = tmp_path / "invalid.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "BUNDLE_MANIFEST.json",
            json.dumps({"sha256": {"decoder-lab/a.py": "wrong"}}),
        )
        archive.writestr("decoder-lab/a.py", "changed")
    with pytest.raises(ValueError, match="SHA-256"):
        module.verify(path)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("../outside.py", "bad")
    with pytest.raises(ValueError, match="Manifest/member"):
        module.verify(path)


@pytest.mark.parametrize(
    "script,arguments",
    [
        ("gpu_checks.py", ["--case", "inference"]),
        ("gpu_rng_resume.py", []),
        (
            "harness_parity.py",
            ["--hellaswag-path", "missing.jsonl", "--harness-checkout", "missing"],
        ),
    ],
)
def test_gpu_scripts_require_execution_flag_without_importing_cuda(
    script, arguments, tmp_path
):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    output = tmp_path / "must-not-exist"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "reproduction/correctness" / script),
            "--output",
            str(output),
            *arguments,
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8"),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    assert result.returncode == 2
    assert "--run-gpu" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output.exists()
