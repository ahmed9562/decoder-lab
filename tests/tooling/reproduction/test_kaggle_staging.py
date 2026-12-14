"""Local staging fixtures only; no Kaggle, GPU or network access."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load(name):
    folder = (
        "scripts/packaging"
        if name == "build_reproduction_bundle"
        else "reproduction/shared"
    )
    spec = importlib.util.spec_from_file_location(name, ROOT / folder / (name + ".py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def staging():
    return load("kaggle_staging")


def jobs(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a").write_bytes(b"abc")
    return (
        source,
        tmp_path / "working",
        [{"name": "fixture", "src": source, "dst": tmp_path / "working"}],
    )


def test_tree_subset_empty_directories_and_reuse(staging, tmp_path):
    source, target, value = jobs(tmp_path)
    (source / ".artifacts").mkdir()
    (source / ".artifacts/tokenizer.json").write_bytes(b"tokenizer")
    (source / "empty").mkdir()
    first = staging.stage(value, report=tmp_path / "report.json", reserve_bytes=0)
    assert first["copied"] == 2 and first["status"] == "completed"
    assert (target / "empty").is_dir()
    assert (target / ".artifacts/tokenizer.json").read_bytes() == b"tokenizer"
    second = staging.stage(value, reserve_bytes=0)
    assert second["verified_existing"] == 2 and second["copied"] == 0
    assert second["plan"]["workers"] == 12
    assert sum(g["required_bytes"] for g in second["plan"]["capacity"]) == 0


def test_single_file_and_nested_selection(staging, tmp_path):
    source, target, value = jobs(tmp_path)
    (source / "nested").mkdir()
    (source / "nested/b").write_bytes(b"choice")
    value[0]["items"] = ["nested/b"]
    staging.stage(value, reserve_bytes=0)
    assert (target / "nested/b").read_bytes() == b"choice" and not (
        target / "a"
    ).exists()
    staging.stage(
        [{"name": "file", "src": source / "a", "dst": target / "renamed.jsonl"}],
        reserve_bytes=0,
    )
    assert (target / "renamed.jsonl").read_bytes() == b"abc"
    # Exercise the other bootstrap form too: an extracted source directory.
    (source / "reproduction/shared").mkdir(parents=True)
    (source / "reproduction/shared/kaggle_staging.py").write_bytes(
        (ROOT / "reproduction/shared/kaggle_staging.py").read_bytes()
    )
    notebook = json.loads(
        (ROOT / "notebooks/kaggle_native_architecture.ipynb").read_text(
            encoding="utf-8"
        )
    )
    bootstrap = next(
        c
        for c in notebook["cells"]
        if "# Shared implementation;" in "".join(c["source"])
    )
    destination = tmp_path / "folder-project"
    namespace = {
        "Path": Path,
        "STAGE_INPUTS": True,
        "SOURCE_INPUT": source,
        "WORK_ROOT": tmp_path / "reports",
        "MAX_WORKERS": 12,
        "OVERWRITE_STAGED": False,
        "COPY_JOBS": [{"name": "source", "src": source, "dst": destination}],
    }
    exec(compile("".join(bootstrap["source"]), "folder-bootstrap", "exec"), namespace)  # noqa: S102 -- trusted notebook fixture, no GPU/network
    assert namespace["STAGED_REPO"] == destination
    assert not (source / "reproduction/shared/__pycache__").exists()


@pytest.mark.parametrize(
    "relative", ["../outside", "/absolute", "nested/../../outside", "C:/absolute"]
)
def test_selection_escape_rejected_before_writes(staging, tmp_path, relative):
    _, target, value = jobs(tmp_path)
    value[0]["items"] = [relative]
    with pytest.raises(ValueError):
        staging.stage(value, reserve_bytes=0)
    assert not target.exists()


def test_same_size_conflict_does_not_silently_skip(staging, tmp_path):
    source, target, value = jobs(tmp_path)
    target.mkdir()
    (target / "a").write_bytes(b"bad")
    with pytest.raises(FileExistsError):
        staging.stage(value, report=tmp_path / "failure.json", reserve_bytes=0)
    assert (target / "a").read_bytes() == b"bad"
    assert json.loads((tmp_path / "failure.json").read_text())["status"] == "failed"
    staging.stage(value, overwrite=True, reserve_bytes=0)
    assert (target / "a").read_bytes() == (source / "a").read_bytes()


def test_failed_overwrite_is_atomic_and_removes_temporary(
    staging, tmp_path, monkeypatch
):
    _, target, value = jobs(tmp_path)
    target.mkdir()
    (target / "a").write_bytes(b"original")

    def interrupted(source, destination):
        Path(destination).write_bytes(b"partial")
        raise OSError("interrupted copy")

    monkeypatch.setattr(staging.shutil, "copy2", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        staging.stage(value, overwrite=True, reserve_bytes=0)
    assert (target / "a").read_bytes() == b"original"
    assert not list(target.glob(".staging-*"))


def test_space_is_grouped_per_actual_filesystem(staging, tmp_path, monkeypatch):
    source, target, value = jobs(tmp_path)
    value.append({"name": "other", "src": source / "a", "dst": tmp_path / "temp/shard"})
    monkeypatch.setattr(
        staging.shutil, "disk_usage", lambda path: SimpleNamespace(free=5)
    )
    with pytest.raises(OSError, match="Insufficient"):
        staging.stage(value, reserve_bytes=0)
    assert not target.exists() and not (tmp_path / "temp").exists()


@pytest.mark.parametrize("where", ["same", "child", "parent", "other_input"])
def test_overlapping_inputs_and_destinations(staging, tmp_path, where):
    source, _, value = jobs(tmp_path)
    if where == "same":
        value[0]["dst"] = source
    elif where == "child":
        value[0]["dst"] = source / "nested"
    elif where == "parent":
        value[0]["dst"] = source.parent
    else:
        other = tmp_path / "other"
        other.mkdir()
        value[0]["dst"] = other
        value.append({"name": "other", "src": other, "dst": tmp_path / "third"})
    with pytest.raises(ValueError, match="overlap"):
        staging.plan(value, reserve_bytes=0)


def test_directory_symlink_check_and_duplicate_targets(staging, tmp_path, monkeypatch):
    source, _, value = jobs(tmp_path)
    real = Path.is_symlink
    monkeypatch.setattr(
        Path, "is_symlink", lambda self: self == source / "a" or real(self)
    )
    with pytest.raises(ValueError, match="Symlink"):
        staging.plan(value, reserve_bytes=0)
    monkeypatch.setattr(Path, "is_symlink", real)
    with pytest.raises(ValueError, match="Duplicate"):
        staging.plan(value + value, reserve_bytes=0)


def test_report_cannot_modify_inputs(staging, tmp_path):
    source, target, value = jobs(tmp_path)
    with pytest.raises(ValueError, match="Report overlaps"):
        staging.stage(value, report=source / "report.json", reserve_bytes=0)
    assert not target.exists()


@pytest.mark.parametrize(
    "member,digest", [("decoder-lab/../escape", None), ("decoder-lab/a", "wrong")]
)
def test_unsafe_or_corrupted_archive_rejected(staging, tmp_path, member, digest):
    source = tmp_path / "bundle.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(member, b"data")
        archive.writestr(
            "BUNDLE_MANIFEST.json",
            json.dumps(
                {"sha256": {member: digest or hashlib.sha256(b"data").hexdigest()}}
            ),
        )
    target = tmp_path / "working"
    with pytest.raises(ValueError):
        staging.stage(
            [{"name": "source", "src": source, "dst": target, "mode": "bundle"}],
            reserve_bytes=0,
        )
    assert not target.exists()


@pytest.fixture(scope="module")
def source_bundle(tmp_path_factory):
    return load("build_reproduction_bundle").build(
        ROOT, tmp_path_factory.mktemp("source") / "bundle.zip"
    )


@pytest.mark.parametrize("name", [p.name for p in (ROOT / "notebooks").glob("*.ipynb")])
def test_notebook_stages_zip_and_routes_all_inputs(name, source_bundle, tmp_path):
    inputs = tmp_path / "input"
    checkpoint = inputs / "checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "best.pt").write_bytes(b"fixture, not model weights")
    shards = inputs / "shards"
    shards.mkdir()
    (shards / "tokens.bin").write_bytes(b"fixture")
    hella = inputs / "hella.jsonl"
    hella.write_bytes(b"{}\n")
    values = {
        "SOURCE_INPUT": str(source_bundle),
        "WORK_ROOT": str(tmp_path / "working"),
        "TEMP_ROOT": str(tmp_path / "temp"),
        "CHECKPOINT_INPUT": str(checkpoint),
        "SHARDS_INPUT": str(shards),
        "HELLASWAG_INPUT": str(hella),
    }
    program = f"""
import ast, json
from pathlib import Path
notebook=json.loads(Path({str(ROOT / "notebooks" / name)!r}).read_text(encoding='utf-8'))
values={values!r}
class Configure(ast.NodeTransformer):
    def visit_Assign(self,node):
        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name=='STAGE_INPUTS':node.value=ast.Constant(True)
            elif name in values:node.value=ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(values[name])],keywords=[])
        return node
scope={{}}
copied=False
for cell in notebook['cells']:
    if cell['cell_type']!='code':continue
    source=''.join(cell['source'])
    tree=ast.fix_missing_locations(Configure().visit(ast.parse(source)))
    exec(compile(tree,'staging-notebook','exec'),scope)
    if copied:break
    copied='STAGED_REPO' in scope
assert scope['REPO']==scope['STAGED_REPO']
assert (scope['REPO']/'reproduction/shared/kaggle_staging.py').is_file()
for variable,key in [('CHECKPOINT','STAGED_CHECKPOINT'),('ARTIFACTS','STAGED_CHECKPOINT'),('DATA','STAGED_SHARDS'),('TRAIN_DATA','STAGED_SHARDS'),('HELLA','STAGED_HELLASWAG'),('HELLASWAG','STAGED_HELLASWAG')]:
    if variable in scope and scope.get(key) is not None:assert scope[variable]==scope[key],(variable,scope[variable],scope[key])
assert scope['MAX_WORKERS']==12
assert Path(scope['STAGING_REPORT']).is_file()
assert scope['STAGING_READY']
scope['STAGE_INPUTS']=False
bootstrap=next(c for c in notebook['cells'] if '# Shared implementation;' in ''.join(c['source']))
exec(compile(''.join(bootstrap['source']),'disabled-staging','exec'),scope)
assert not scope['STAGING_READY']
assert 'STAGED_REPO' not in scope
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8"),
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
