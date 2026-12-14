# Decoder Lab guide

Start with the [5-minute quickstart](QUICKSTART.md) for a local CPU demo. This
guide covers configuration and everyday model workflows; contributor tasks are
in the [developer guide](DEVELOPMENT.md).

Decoder Lab is installed as `decoder-lab`, imported as `decoderlab`, and
provides `decoderlab-*` command-line tools. The released model is
**DecoderLab-124M**. Model weights are distributed separately from the source.

## Choose a compute backend

The project requires `torch>=2.4`; it does not require torchvision or
torchaudio. Installing the project alone does not guarantee a CUDA-enabled
PyTorch build.

| System | Backend choices | PyTorch selector |
| --- | --- | --- |
| Windows | CPU or NVIDIA CUDA | Windows |
| Linux | CPU or NVIDIA CUDA | Linux |
| WSL2 | CPU or NVIDIA CUDA when GPU access is configured | Linux |
| macOS | CPU; MPS device selection is not implemented | Mac |

These are setup paths, not a claim that every OS, Python, and hardware
combination has been tested. GPU DDP and published GPU experiment workflows
target Linux/WSL2 CUDA.

For CPU on Windows, Linux, or WSL2, install the explicit CPU wheel before
installing the project:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python scripts/check_environment.py --device cpu
```

On macOS, use `python -m pip install torch` instead of the CPU index command.

For NVIDIA CUDA, use the [official PyTorch selector](https://pytorch.org/get-started/locally/)
to choose a build compatible with your OS, Python, GPU, and driver. Select
Linux inside WSL2. Install that build first, then install the project and run:

```sh
python -m pip install -e .
python scripts/check_environment.py --device cuda
```

CUDA verification fails if CUDA is unavailable or GPU computation fails; it
does not fall back to CPU. CPU verification only runs CPU computation and does
not initialize CUDA. See [Results](RESULTS.md) for tested environments and
limitations.

## Run a complete local workflow

The example creates a corpus and four YAML files under `runs/learning`. It
refuses to overwrite that directory; use `--output-dir runs/learning-2` for a
separate run.

```sh
python examples/create_learning_run.py
decoderlab-train-tokenizer --config runs/learning/tokenizer.yaml
decoderlab-prepare --config runs/learning/prepare.yaml
decoderlab-train --config runs/learning/train.yaml
decoderlab-evaluate --checkpoint runs/learning/checkpoints --device cpu --eval-iters 2
decoderlab-generate --checkpoint runs/learning/checkpoints --device cpu --prompt "The robot" --tokens 20
decoderlab-resume --config runs/learning/resume.yaml
```

This educational workflow uses repeated synthetic text and a tiny CPU model.
It demonstrates artifacts and saved state, not meaningful generalization or
model quality. Its resume configuration extends the total token target from
512 to 768; it does not add 768 more tokens. For a one-command demo, use
`decoderlab-demo --output-dir runs/demo`.

Local TXT input is one nonempty document per line. Local JSONL input is one
object with a `text` string per line. Preparation appends EOS and separates
documents before writing train/validation shards. This does not remove
near-duplicate or related-source leakage from a real dataset.

## Configure commands

All seven commands accept `--help`. Start from the YAML templates in `configs/`;
they include required values, defaults, and conditional examples. Relative
paths in YAML are interpreted from the working directory, not from the YAML
file's directory. Use fresh output directories for preparation and independent
runs.

| Command | Purpose | Typical input |
| --- | --- | --- |
| `decoderlab-train-tokenizer` | Train and save a BPE tokenizer | `--config configs/tokenizer.yaml` |
| `decoderlab-prepare` | Tokenize documents and publish shards | `--config configs/prepare.yaml` |
| `decoderlab-train` | Train from prepared shards | `--config configs/train.yaml` |
| `decoderlab-resume` | Continue from saved training state | `--config configs/resume.yaml` |
| `decoderlab-evaluate` | Evaluate loss and/or HellaSwag | `--checkpoint PATH` |
| `decoderlab-generate` | Generate text from a checkpoint | `--checkpoint PATH` |
| `decoderlab-demo` | Run an offline CPU pipeline | `--output-dir NEW_PATH` |

The YAML templates reference the generated
[JSON Schema](../schemas/config.schema.json) for editor completion and
validation. Regenerate the four standard templates and schema with:

```sh
python scripts/generate_config_artifacts.py
```

By default this writes to `configs/` and `schemas/`. Use `--output-dir PATH`
to preview elsewhere, `--task train` to select one task, or `--check` to verify
generated files without writing.

### YAML validation and editor support

The Pydantic config models define the accepted YAML fields, defaults,
constraints, and field descriptions. They validate the configuration when a
command loads it; unknown keys, invalid values, and incompatible options are
reported as configuration errors. The same models generate the JSON Schema
used by the YAML extension for editor completion and diagnostics. Editor
feedback is helpful before running a command, but runtime validation remains
authoritative.

The checked-in templates are generated from that configuration metadata. They
show defaults and examples close to the fields they describe. To inspect or
regenerate them, use the artifact-generator command above; use `--output-dir`
for a preview instead of writing to the project's `configs/` and `schemas/`.

Use literal YAML values rather than expressions such as
`block_size * batch_size`. For optional values, omit a field to use its default
or retain a saved value; explicit `null` is not accepted.

Tokenizer and preparation commands support a YAML file or individual flags,
not a mixture. They accept `--revision` for FineWeb; local input rejects it.
Local TXT/JSONL workflows do not require the optional `data-prep` extra.
Training never reruns tokenizer training or data preparation. The model
vocabulary is inferred from the saved tokenizer.

### Evaluation settings

Loss evaluation uses `evaluation.iterations` iterations per split per process.
`evaluation.batch_size` sets sequences per evaluation iteration; when omitted,
it uses `training.batch_size`. For example, 100 iterations at batch size 4
evaluate 400 sequence slots per split per process.

Standalone evaluation uses settings saved with the checkpoint unless its CLI
options override them. Resume can override evaluation settings in its YAML;
omitted values retain the saved settings. HellaSwag has separate scoring
batching and example-limit settings. Older `evaluation.batches` configs remain
readable as an alias for `iterations`; setting both is an error.

## Resume and move checkpoints

Resume restores the latest weights, optimizer, scheduler, scaler, counters, and
available sampler/RNG state. Omitted overrides keep saved settings. Same-world-
size sampler/RNG restoration is required for exact continuation; changing world
size does not provide exact resume. Legacy checkpoints can warn about missing
identity or RNG guarantees.

A path change is compatible when dataset content is unchanged. Substituting a
new dataset is not the same run and is rejected by new v2 content identities.
CPU-only RNG snapshots cannot provide missing CUDA RNG state for exact
CPU-to-CUDA continuation.

For inference, keep `best.pt`, `config.yaml`, and `tokenizer.json` together.
New v2 checkpoints also require their referenced `.artifacts` sidecars; root
convenience copies alone are not sufficient. Do not edit the saved tokenizer
mapping to work around a vocabulary mismatch.

## Evaluate HellaSwag

Supply a local labeled validation JSONL; evaluation does not download the data
automatically. To skip prepared training/validation shards and score only
HellaSwag:

```sh
decoderlab-evaluate --checkpoint /path/to/model --hellaswag-only --hellaswag-path /path/to/hellaswag_val.jsonl --hellaswag-max-examples 0 --device cpu
```

`--hellaswag-max-examples 0` selects all examples. The HellaSwag batch size
counts candidate windows, not questions or training sequences. Read the
[evaluation protocol](RESULTS.md#hellaswag-protocol) before comparing scores.

## Generate text

```sh
decoderlab-generate --checkpoint /path/to/model --prompt "Public libraries provide access to books and information." --tokens 128 --temperature 0.8 --top-k 50 --top-p 0.9 --device cpu
```

Generation samples by default and does not stop at EOS unless configured to do
so. `--tokens` limits newly generated tokens. Sampled output varies between
runs; the CLI does not expose a seed. Use `--greedy` for greedy decoding or
`--no-kv-cache` to disable caching.

The released model is pretrained for text completion, not instruction
following or reliable factual assistance. Read the [model card](MODEL_CARD.md)
and [recorded examples](data/generation/samples.csv).

## Use the Python API

```python
from decoderlab.api import evaluate_checkpoint, generate, load_tokenizer

tokenizer = load_tokenizer("data/tokenizer.json")
print(tokenizer.decode(tokenizer.encode("Hello, world!")))

text = generate(
    checkpoint_dir="runs/learning/checkpoints",
    prompt="The robot",
    max_new_tokens=20,
    device="cpu",
)
scores = evaluate_checkpoint("runs/learning/checkpoints", device="cpu")
```

`decoderlab.api` exposes functions; it is not a server. Use keyword arguments
and CLI `--help` for option defaults. The Python API supports additional
generation controls, including temperature, top-k/top-p/min-p, repetition
controls, and optional KV caching.

## Compare tokenizers

```sh
python scripts/compare_tokenizers.py original.json candidate.json --output comparison.json
```

An optional UTF-8 corpus can be supplied with `--corpus`; use one sample per
line. The report compares byte and runtime semantics over fixed and optional
samples. Passing a finite comparison does not establish historical training
provenance.

## Next steps

- See [Reproducing the results](REPRODUCING.md) for experiment setup and
  published workflows.
- See [Results](RESULTS.md) for measurement methodology and limitations.
- See the [model card](MODEL_CARD.md) for model capabilities and cautions.
- Contributors: continue to the [developer guide](DEVELOPMENT.md).
