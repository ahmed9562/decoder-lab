# Reproducing the results

There are three different tasks: redraw the figures from included measurements,
rerun an experiment, or train another model. Choose the task first; none of the
notebooks retrains the completed 10B-token model automatically.

## Get a self-contained source bundle

Download `decoderlab-reproduction.zip` and `SOURCE_SHA256SUMS.txt` from
[release v0.1.0](https://github.com/ahmed9562/decoder-lab/releases/tag/v0.1.0),
or build the bundle locally as described below. Model artifacts are hosted
[separately](https://huggingface.co/ahmed9562/decoder-lab123.6M).

From a checkout or extracted source distribution, run:

```sh
python scripts/packaging/build_reproduction_bundle.py
python scripts/packaging/build_reproduction_bundle.py --verify dist/decoderlab-reproduction.zip
```

The ZIP contains one `decoder-lab/` directory with source, configs, notebooks,
experiment workers, tests, documentation and compact measured exports. Its
`BUNDLE_MANIFEST.json` lists SHA-256 digests. Archive timestamps use fixed
packaging values, not project-event dates. Existing outputs are not overwritten;
use `--output /new/path/bundle.zip` for another build.

The bundle excludes virtual environments, caches, internal notes, raw experiment
archives, downloaded external source, datasets and model weights. It is built
from the current reviewed files, including uncommitted changes, rather than Git
HEAD. A repository ZIP and a wheel serve different purposes; see
[building distributions](DEVELOPMENT.md#build-distributions).

For Kaggle, upload this source ZIP as an input and import the desired `.ipynb`
from its `notebooks/` directory. The notebook's first setup section can extract
the ZIP and stage other inputs automatically; see [input staging](#stage-kaggle-inputs).
Its study support is
under `REPO / 'reproduction/<study>'`; shared helpers are in
`reproduction/shared/` and report readers in `reproduction/analysis/`.
No parent project or
private experiment directory is needed. Use a fresh kernel when switching
notebooks: different study helpers intentionally have local module names.

Use a separate environment or session for the model comparison, which pins
historical dependency versions. Current FineWeb preparation uses the `data-prep`
extra's compatibility range and reads ordered Parquet shards synchronously.
Reinstall that extra before reusing a comparison environment
for online preparation; prepared-shard training does not use this backend.

## Stage Kaggle inputs

Mounted inputs and writable session storage can have different I/O behavior.
All nine notebooks include the same setup pattern, with only the inputs required
by that study. Before any GPU experiment:

1. Set `SOURCE_INPUT` to the attached reproduction ZIP, or an extracted project
   root containing `scripts/` and `src/`. A ZIP needs no prior manual extraction:
   the bootstrap loads its staging helper, then verifies/extracts its contents.
2. Set the checkpoint, shard and evaluation paths shown for that notebook.
   Optional `HARNESS_INPUT` can copy an already-prepared checkout including
   `.git`. Set an unused input to `None` or edit `COPY_JOBS` deliberately.
3. Review the printed copy jobs, retain `MAX_WORKERS = 12`, and set
   `STAGE_INPUTS=True`. These are configurable defaults; twelve workers were
   chosen from the project's prior setup experience, not a universal optimum.
4. Run the next staging cell. It prints a detailed file/size/capacity plan before
   copying and writes an input-staging JSON report. After success, the experiment
   configuration automatically uses the staged paths.
5. Review the separate experiment plan and complete any optional resource setup
   before enabling GPU execution. Copying is outside measured experiment windows.

| Input | Default staged destination |
| --- | --- |
| Source ZIP or extracted project | `/kaggle/working/decoder-lab` |
| Checkpoint bundle, including immutable sidecars | `/kaggle/working/checkpoint10B` |
| Prepared train/validation shards | `/kaggle/temp/fineweb10B` |
| Local HellaSwag JSONL | `/kaggle/working/hellaswag/hellaswag_val.jsonl` |
| Optional clean harness checkout | `/kaggle/working/lm-evaluation-harness` |

This keeps large shards out of working storage while retaining reports and other
inputs there. `WORK_ROOT` and `TEMP_ROOT` are editable. Do not assume fixed
20/60-GB capacities: session limits can differ. The helper checks available
filesystem space and combines requirements when both paths share a filesystem;
it cannot infer every platform-specific directory quota. Treat scratch data as
disposable and retain report ZIPs separately before ending the session.

Directory jobs preserve the tree, including `.artifacts` and empty directories;
`items` optionally selects relative paths within a source. File jobs copy to the
exact destination filename. ZIP extraction supports the verified reproduction
bundle, not arbitrary dataset archives. Input paths and symlinks cannot redirect
copies outside their intended trees. Sources are never rewritten or deleted.

`OVERWRITE_STAGED=False` verifies existing file contents with SHA-256 and reuses
only exact matches; a different existing file fails explicitly. This verification
can reread large datasets on a rerun. `True` deliberately replaces destination
files using a temporary complete copy, without changing the mounted source.
Neither mode deletes extra destination files, so use a fresh destination when
changing datasets or source versions to avoid mixing trees. Individual writes
are atomic replacements; a whole multi-file staging operation is not atomic.

Regular-file metadata is preserved, including executable bits needed to keep a
copied harness checkout clean. First-time ordinary copies use fast file copying
plus size/source-change checks, not a second full checksum pass over every shard.
Source ZIP members
are digest-checked. Subsequent dataset/checkpoint identity checks remain separate.
Keep the staging report with experiment reports: copying warms storage caches
and changes input placement, so these experiments are not cold-storage tests.

With `STAGE_INPUTS=False`, nothing is copied and no helper is loaded from mounted
inputs. Existing local paths can still be supplied in the experiment configuration.
The setup never installs dependencies, downloads resources or initializes CUDA.

## Choose a reproduction level

### Redraw the publication figures on CPU

```sh
python -m pip install -e ".[plots]"
python scripts/plotting/plot_release_figures.py --output runs/figures
```

The output directory must be new. This uses only included CSV/JSON measurements,
with no smoothing or invented observations. It does not run a model or establish
new performance results.

### Rerun selected measurements on GPU

Select a notebook from the table below. GPU execution is disabled by default.
Read the configuration and printed job plan before enabling execution. Network
setup is separately opt-in; enabling GPU execution is not permission to replace
the environment's torch build or silently change the workload after failure.

The original GPU studies used Tesla T4s and PyTorch 2.11.0+cu130. The architecture
workers require two T4s; results on different hardware, software or allocations
are new measurements, not guaranteed numerical reproductions of the tables.
The comparison setup pins Transformers 4.57.1, datasets 4.4.1 and the recorded
harness commit. Its Python 3.13 environment is also the reference for external
architecture source extraction. Check an installed CUDA-capable torch before
running; the [installation guide](GUIDE.md#choose-a-compute-backend) explains how.

### Train another model

Follow the [complete workflow](GUIDE.md#run-a-complete-local-workflow), then use
`configs/final_run.yaml` deliberately if reproducing the model configuration.
Training is separate from the short disposable branches used in benchmarks.
The exact historical tokenizer-training recipe is unavailable and the data
revision is reconstructed; the [model card](MODEL_CARD.md#data-and-tokenizer)
describes these limits. A new tokenizer/data preparation run is not an exact
reconstruction of the historical artifacts merely because its config is similar.

## Published claims and their notebooks

Each final supporting study is included. Intermediate kernel investigations and
superseded pilots beyond the bounded correctness notebook are not included.
The machine-readable [study index](../reproduction/manifest.json) records the
selected sources and packaging status.

| Result / check | Notebook | GPU requirement | Additional inputs |
| --- | --- | --- | --- |
| Cache, AMP skip and tiny resume checks; exploratory pilot | [Correctness](../notebooks/kaggle_correctness_checks.ipynb) | Full plan: two | Final bundle, shards, HellaSwag, clean pinned harness |
| Compilation, monitoring, prefetch, strong/weak scaling, Systems capture and full native parity | [Performance](../notebooks/kaggle_performance_study.ipynb) | Two | Same; optional Nsight binaries/permissions |
| Unequal card speeds and conditional rank/resident-input diagnostics | [GPU balance](../notebooks/kaggle_gpu_balance.ipynb) | Two | Final bundle, shards |
| Individual native architecture substitutions | [Architecture ablations](../notebooks/kaggle_native_architecture.ipynb) | Two T4s | Pinned external model source; synthetic tokens, no weights/data |
| Positive-only versus all changes and external reference | [Combined architectures](../notebooks/kaggle_positive_combination.ipynb) | Two T4s | Same external source; synthetic tokens |
| Eighteen recorded text completions | [Generation samples](../notebooks/kaggle_generation_showcase.ipynb) | One | Final inference bundle |
| Full-prefix versus final-position vocabulary projection, cache off/on | [Generation head](../notebooks/kaggle_generation_head.ipynb) | One | Final inference bundle; frozen original model is included |
| Scored positions, cross-example batching, bucketing and train/eval integration | [HellaSwag efficiency](../notebooks/kaggle_hellaswag_publication.ipynb) | Default two; one supported | Final bundle, HellaSwag; shards for integration |
| Eight-model B1 comparison and optional batch-numerics diagnostics | [Model comparison](../notebooks/kaggle_model_comparison_study.ipynb) | One | Local DecoderLab bundle; explicit setup downloads external checkpoints/tokenizers, HellaSwag and harness |

The completed-run curves come from preserved training metrics, not a short
notebook. Their compact exports are in [final run data](data/final_run/).
The performance notebook includes unchanged-checkpoint loss/HellaSwag checks,
but it does not recreate nine historical sessions or their missing metadata.

## Inputs and setup

### Final model bundle

Supply trusted final `best.pt`, matching `config.yaml` and `tokenizer.json` in
one directory. Keep `latest.pt`/metrics if supplied, and keep referenced
`.artifacts` for newer v2 bundles. See [artifact identity](MODEL_CARD.md#artifacts-and-inference).
Set `CHECKPOINT` or `ARTIFACTS` in the notebook to that directory.

Model weights are separate inputs, not hidden inside the source ZIP. The
[artifact inventory](data/final_run/artifact_inventory.csv) identifies the
historical files. Until a distribution location is supplied, these workflows
require your existing local bundle; no download URL is implied.

### Prepared training data

Set `DATA` or `TRAIN_DATA` to a directory containing prepared train/validation
shards and manifests. Use the original matching data when comparing against the
recorded run. Creating new data uses the [preparation workflow](GUIDE.md#run-a-complete-local-workflow);
use the same tokenizer and record the exact dataset revision and preparation
settings. Original training shards are not distributed in this source bundle.
Neither identical file sizes nor matching configuration proves content identity.

Architecture and standalone generation studies do not need these shards.
For the HellaSwag efficiency notebook, setting `RUN_INTEGRATION=False` deliberately
omits the training-cycle jobs; that does not reproduce their results.

### Labeled HellaSwag file and pinned harness

Use all 10,042 validation examples. The model-comparison setup can explicitly
download the pinned dataset and export the matching JSONL; its resource lock
records the file path and SHA-256. For that notebook, set
`DOWNLOAD_RESOURCES=True` only after inspecting both plans, then run the setup
cell. It downloads seven external checkpoints, so allow network access and
sufficient storage. Do not execute that cell during a timing window.

The resource setup is also available explicitly:

```sh
python reproduction/model_comparison_study/setup_resources.py --download --resources /kaggle/working/comparison-resources
```

Read `resources.json` for the exported dataset path and harness path. The dataset
SHA-256 for the shared comparison is
`d5c08c3e5771307e73886dc9d2744df8ca5f372a7857f32fe77df8c58942f950`.
You can supply that JSONL to other notebooks, adjusting their `HELLA` or
`HELLASWAG` field. The model-comparison setup downloads all external models;
it is not the minimal way to obtain only a dataset file.

The harness pin is `d6de81643928d653435c431bae19945d41d32520`. Native-parity
workers require an installed clean Git checkout with its `.git` directory,
not just a source archive. The performance notebook has its own explicit
optional harness setup. The correctness notebook expects prior setup.

### External architecture reference

The external GPT-2 model definitions are retrieved from their recorded upstream
source rather than silently bundled under this project's license. Review its
repository/terms. The setup verifies both the original source digest and the
extracted classes, and does not execute the original training program.

```sh
python reproduction/setup_external.py --download --study reproduction/native_architecture
python reproduction/setup_external.py --download --study reproduction/positive_combination
```

Alternatively pass `--source /path/to/gpt124_speedup.py` instead of `--download`
for offline setup. Each architecture notebook includes this explicit setup
option after its dry plan. No network is needed for the actual timed runs.

### Profiling tools

Nsight Systems must already be installed and permitted by the host. Nsight
Compute is disabled in the Kaggle notebook defaults because counters are denied.
On a host with permitted counters, add `"ncu"` to the notebook's `GROUPS` selection.
The performance notebook records missing tools or denied counters rather than
pretending a capture succeeded. Compute counters were unavailable in the
published environment; another failure is not a new counter measurement.

For existing exported eager/compiled SQLite captures, run offline CPU analysis:

```sh
python reproduction/analysis/analyze_nsight_sqlite.py /path/to/sqlite-exports /new/path/analysis
```

That input directory must contain `eager.sqlite` and `reduce-overhead.sqlite`.
This command analyzes captured work; it does not run a GPU profile.

## Execution and interpretation

1. Start a fresh kernel, extract the source and set the paths. Keep output
   outside model/data/source input directories and use a fresh output per run.
2. Inspect the complete plan, GPU count, work, repetitions and hard limits.
   Leave execution disabled while inspecting. Perform only the required
   optional setup, then recheck the CUDA torch environment.
3. Enable the selected run flag and execute. For the model comparison, Part 1
   and Part 2 have separate flags and outputs; complete Part 1 first.
4. Preserve failures, OOM, unavailable tools and partial runs. Do not silently
   lower batch size or precision and label the changed result as the same trial.
5. Run the independent report/archive cell, including after interruption when
   reports exist on disk. Keep manifests, logs and per-rank results. Inspect
   archive exclusions for oversized captures; retain those separately.
6. Verify input/source hashes, counts, correctness gates and matching repetition
   identities before forming ratios or combining sessions.

| Study | Default work / hard budget scope |
| --- | --- |
| Correctness/pilot | 17 subprocesses; two-hour aggregate subprocess budget. |
| Performance | 48 jobs, five repetition blocks; eight-hour aggregate budget. |
| GPU balance | Nine initial, up to eleven conditional jobs; four-hour aggregate budget. |
| Individual architecture | 16 independent jobs, two repetitions, 1,200-second cap per job. |
| Combined architecture | 16 jobs, four repetitions, 1,200-second cap per job. |
| Generation samples | 18 continuations, 128 new tokens each; not a throughput benchmark. |
| Generation head | One gate and 36 benchmark jobs, three repetitions; per-job limits are printed. |
| HellaSwag efficiency | One gate, 15 complete-file timings, ten integration cycles; four-hour aggregate budget. |
| Model comparison | 17 Part 1 jobs/four-hour budget; optional nine Part 2 jobs/two-hour budget. |

Caps are not runtime estimates and do not guarantee completion within a Kaggle
quota. Hashing, setup and final exports can add time beyond a worker budget.
The architecture studies bound each job, not the whole study with a separate
aggregate deadline. Use the printed plan to assess the maximum commitment.

### What counts as a successful reproduction?

- **Correctness:** finite results, matching tokenization/targets, required rank
  reports and parity within the fixed tolerances. A completed process is not
  itself a passing correctness gate.
- **Performance:** compare matching work and timing scope, after warmup, across
  completed repetitions. Expect hardware/allocation variability; do not require
  identical tokens/s to call the method reproduced.
- **Quality comparison:** every model uses B1, its own tokenizer, the same
  questions and pinned protocol. Report both accuracy metrics and missing rows.
  Do not substitute model-card scores for a failed local run.
- **Generation:** retain all completions and settings. Exact sampled text can
  differ across execution environments; selected readable text is not a quality
  benchmark.
- **Integration:** successful return to training with gradients/optimizer state
  resident. Standalone evaluation memory does not prove the full cycle fits.

See [Results](RESULTS.md) for numerical outcomes and boundaries, including why
matched-logit agreement differs from batch-size invariance.

## Verification status of these packaged workflows

The underlying experiments produced the archived measurements in Results.
The public layout is a packaging adaptation, not a new GPU measurement. It
retains the frozen generation/evaluation baselines, pins the observed OPT and
GPT-Neo revisions, and applies the frozen evaluator adapter to the integration
baseline as well as optimized variants so later supported-code changes cannot
silently optimize the control.

CPU checks cover plans, packaging safety, frozen baselines and small numerical
regressions. Actual external-library integration and CUDA execution remain
bounded by the existing recorded studies; they were not rerun after this public
layout adaptation. New run results must record their own environment and source
digests. This guide does not claim exact historical timing on the new layout.

GPU verification pending: smoke verification of the packaged
workflows and the explicit frozen-baseline integration adapter before claiming
new-layout CUDA verification. No full repetition of every study is required
merely to redraw figures or inspect the code.

## After the run

Every notebook ends with an independent **Analyze and download results** cell.
Run it after completion or interruption. It reads JSON reports on the CPU,
preserves the raw run, and creates a separate `*-analysis/` directory and ZIP:

- `report.html` and `report.md`: job completion, explicit checks, measurements,
  eligible paired throughput ratios and published-reference comparisons.
- `metrics.csv`: unrounded valid observations, including their recorded settings.
- `analysis.json`: checks, per-job issues, samples, settings and comparison reasons.

Download both the raw `*-reports.zip` and the analysis ZIP. The raw archive is
the evidence; the analysis is a convenience for reviewing it. Model comparison
analyzes quality and diagnostics separately.

To analyze a downloaded ZIP or run directory locally, from the repository root:

```bash
python reproduction/analysis/analyze_reproduction.py path/to/study-reports.zip --output results/study-analysis
```

Use a fresh output path on each invocation; existing analyses are never replaced.
For an archive containing several runs, analyze them individually using
`--root path/to/run`. No model loading, GPU execution, network access or optional
plotting dependency is required.

A completed job is not automatically a passed correctness check. Failed checks,
missing ranks, skipped optimizer updates and incomplete correctness gates prevent
affected measurements from qualifying. Missing conditional GPU-balance diagnostics
need interpretation against the saved plan and gate. Capture completion alone
does not establish that a profile supports a particular explanation.

Reference measurements are in `docs/data/reproduction/reference.json`, derived
from the retained reports underlying the published studies. Performance uses the
first four original blocks and the completed replacement fifth block. Comparison
requires matching available recorded fields; missing or changed fields withhold
the delta. Matching those fields does **not** prove identical historical code,
GPU operating conditions or complete protocol equivalence. Architecture timings
in particular do not record every precision detail. Inspect the saved plan and
published methods before interpreting a difference. Reference entries are absent
for illustrative generation samples and diagnostic-only measurements.

Within-run ratios require a matching repeat and declared input/settings identity.
The analyzer supports generation-head, standalone HellaSwag and architecture
contrasts; it does not invent pairings for other studies. It reports medians and
ranges, without interpolating missing measurements or inferring causes. For
custom figures or further statistics, use the exported CSV/JSON and preserve
those provenance checks.
