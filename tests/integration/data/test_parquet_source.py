"""Real local Parquet I/O and fresh-process exit; no dataset/network downloads."""

import io
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from decoderlab.data.preparation import fineweb


def write_shard(path, rows):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)


def test_metadata_shard_order_is_preserved(monkeypatch):
    datasets = pytest.importorskip("datasets")
    arrow = pytest.importorskip("pyarrow")
    monkeypatch.setattr(datasets, "__version__", "5.0.0")
    monkeypatch.setattr(arrow, "__version__", "23.0.1")
    builder = SimpleNamespace(
        config=SimpleNamespace(data_files={"train": ["z.parquet", "a.parquet"]})
    )
    called = []
    monkeypatch.setattr(fineweb, "load_dataset_builder", lambda *a, **k: builder)

    def records(paths):
        called.extend(paths)
        for text in paths:
            yield {"text": text}

    monkeypatch.setattr(fineweb, "iter_parquet_records", records)
    assert list(fineweb.iter_fineweb_records("sample-10BT", "train")) == [
        {"text": "z.parquet"},
        {"text": "a.parquet"},
    ]
    assert called == ["z.parquet", "a.parquet"]
    with pytest.raises(ValueError, match="no files"):
        list(fineweb.iter_fineweb_records("sample-10BT", "missing"))


@pytest.mark.parametrize("stop", ["complete", "cancel", "bad_schema"])
def test_native_reader_closes_handles_and_reads_on_calling_thread(
    tmp_path, monkeypatch, stop
):
    fsspec = pytest.importorskip("fsspec")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "data.parquet"
    rows = [
        {"text": f"line {i}\nsecond line", "token_count": i + 1, "unused": "ignored"}
        for i in range(8)
    ]
    write_shard(path, [{"other": 1}] if stop == "bad_schema" else rows)
    calls, sources, readers = [], [], []
    reader_thread_id = threading.get_ident()

    class Tracked(io.BytesIO):
        def read(self, size=-1):
            calls.append(threading.get_ident())
            return super().read(size)

    def opened(*args, **kwargs):
        source = Tracked(path.read_bytes())
        sources.append(source)
        return source

    original = pq.ParquetFile

    def construct(*args, **kwargs):
        reader = original(*args, **kwargs)
        readers.append(reader)
        return reader

    monkeypatch.setattr(fsspec, "open", opened)
    monkeypatch.setattr(pq, "ParquetFile", construct)
    stream = fineweb.iter_parquet_records([str(path)])
    if stop == "bad_schema":
        with pytest.raises(TypeError, match="text column"):
            list(stream)
    elif stop == "cancel":
        assert next(stream) == {"text": rows[0]["text"], "token_count": 1}
        stream.close()
    else:
        assert list(stream) == [
            {"text": r["text"], "token_count": r["token_count"]} for r in rows
        ]
    assert calls and set(calls) == {reader_thread_id}
    assert all(source.closed for source in sources)
    assert all(reader.closed for reader in readers)


def test_real_shards_keep_file_row_order_and_unicode(tmp_path):
    pytest.importorskip("fsspec")
    first, second = tmp_path / "z.parquet", tmp_path / "a.parquet"
    rows = [
        {"text": "Caf\u00e9 \U0001f600\nnext line", "token_count": 3},
        {"text": "", "token_count": 0},
    ]
    write_shard(first, rows)
    write_shard(second, [{"text": "last", "token_count": 5}])
    assert list(fineweb.iter_parquet_records([str(first), str(second)])) == rows + [
        {"text": "last", "token_count": 5}
    ]


def test_token_cap_pipeline_exits_fresh_process(tmp_path):
    pytest.importorskip("fsspec")
    path = tmp_path / "data.parquet"
    rows = [
        {"text": "A reader learns from books and public libraries.", "token_count": 2}
    ] * 256
    write_shard(path, rows)
    script = """
import sys,json
from pathlib import Path
from decoderlab.data.preparation import fineweb
from decoderlab.tokenizer import training as train_tokenizer
from decoderlab.data.preparation import pipeline as prepare_fineweb
from decoderlab.tokenizer import FastBPETokenizer
root=Path(sys.argv[1]); path=root/'data.parquet'
# Only Hub metadata is replaced; Parquet reads/training/preparation are real.
fineweb.iter_fineweb_records=lambda *a,**k: fineweb.iter_parquet_records([str(path)])
prepare_fineweb.get_dataset_document_count=lambda **k: None
train_tokenizer.train_tokenizer(root/'tokenizer.json',96,'sample-10BT',None,6)
tok=FastBPETokenizer.load(root/'tokenizer.json')
assert tok.decode(tok.encode('A reader learns from books and public libraries.')) == 'A reader learns from books and public libraries.'
prepare_fineweb.prepare_data(root/'tokenizer.json',root/'prepared',max_tokens=128,validation_every=2,batch_size=2)
for split in ('train','validation'):
    manifest=json.loads((root/'prepared'/split/'manifest.json').read_text())
    assert manifest['num_documents']>0 and manifest['num_tokens']>0
print('PIPELINE RETURNED NORMALLY',flush=True)
"""
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="-1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[3] / "src"),
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=env,
        capture_output=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert b"PIPELINE RETURNED NORMALLY" in result.stdout
