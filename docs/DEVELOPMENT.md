# Developer and testing guide

This guide covers contributor setup, the project task menus, tests, reports,
and package builds. For model configuration and everyday use, see the
[user guide](GUIDE.md). For a clean CPU demo, see the
[5-minute quickstart](QUICKSTART.md).

## Set up the development environment

Follow the [quickstart](QUICKSTART.md) to create a virtual environment and
install PyTorch. Then install development and terminal-menu dependencies:

```sh
python -m pip install -e ".[dev,ui]"
```

Install optional extras only when needed:

```sh
python -m pip install -e ".[data-prep]"  # online dataset preparation
python -m pip install -e ".[plots]"      # plotting
```

In an editable install, ordinary Python source edits usually need no reinstall.
Reinstall after changing package metadata, dependencies, or console entry
points.

## Use the terminal developer menu

The inline terminal launcher is the recommended way to browse and run developer
tasks. It works in the VS Code integrated terminal or a terminal in another
IDE; it does not depend on VS Code's picker UI.

From the project root:

| Action | Command |
| --- | --- |
| Open the interactive menu | `python scripts/dev_tools.py` |
| Open the same menu through the task runner | `python scripts/task_runner.py --menu` |
| List presets without running them | `python scripts/task_runner.py --list` |

The launcher is an inline menu, not a full-screen dashboard. Use Up/Down and
Enter to choose a category, task, and variation. Escape returns to the previous
level; at the top level it exits. Review any requested inputs, then choose
**Run**. The task takes over the terminal, preserving interactive output and
prompts such as `sudo`. When it finishes, the launcher shows the exit status
and duration, then returns to the menu. Ctrl+C interrupts a running task.

In VS Code, the **Decoder Lab: Developer tools** task opens the same launcher
and respects the saved task interpreter. Install the `ui` extra in that
environment. In another IDE, activate the intended environment and run the
Python command from its terminal.

### Menu areas

| Area | Main choices | What it helps with |
| --- | --- | --- |
| Environment | Verify CPU/CUDA; set task and CPU-test interpreters | Check execution or choose which Python environment tasks use |
| Tests | Run/preview suites or test types; select CPU/GPU; Windows compatibility; rebuild reports | Verify behavior at the scope and compute mode you need, or inspect the Windows CPU-test workaround |
| Coverage | Generate CPU or CPU+GPU coverage; rebuild a saved report | Measure the full suite or view an existing measurement |
| Quality | Lint, formatting, type checks, or all | Catch style and static-analysis issues |
| Build | Source distribution, wheel, both, reproduction bundle, repository ZIP | Package the project or prepare experiment sources |
| Mutation | Set up Linux, manage campaigns, run/resume, inspect/export, advanced checks | Explore whether tests detect small code changes |
| VS Code shortcuts | Supported workspace process tasks and their inputs | Access selected VS Code tasks from the terminal menu |

The table summarizes the menu; available choices can change as task presets
evolve.

## VS Code task pickers (optional)

The workspace also provides native VS Code pickers for users who prefer them:

- **Tests** — run or preview suites and test types.
- **Environment** — verify CPU/CUDA execution or configure the task interpreter.
- **Quality** — run lint, formatting, and type checks.
- **Build** — create source, wheel, reproduction, or repository archives.
- **Mutation** — run campaigns and inspect or export reports.

These are convenient inside VS Code, but are not required. The terminal menu
works across IDEs, and scripts remain available directly for automation. VS
Code pickers use fixed choices. A saved task interpreter affects task
execution only; it does not change global Python, terminal activation, or the
editor/debugger environment.

If tools appear missing, check the **Selected Python:** line in task output,
select the environment where `.[dev,ui]` is installed, and rerun. Tasks do not
silently install tools into global Python.

## Quality checks

From the project root:

```sh
ruff check .
ruff format --check .
pyright --pythonpath .venv/bin/python
```

On Windows, use `.venv\Scripts\python.exe` as the Pyright interpreter path.
In VS Code, **Decoder Lab: Quality: Check** offers lint, formatting, types, or
all checks. **Quality: Format** changes files; formatting checks do not.

## Run tests

The terminal menu offers **Tests → Run suite** or **Preview suite**. Suites
are **Quick**, **Runtime**, **Tooling**, and **All**, corresponding to the
`quick`, `core`, `tooling`, and `full` tiers. Preview shows the planned run
without executing tests or querying CUDA.

CPU-only commands:

```sh
python scripts/testing/run_cpu_regression.py --tier quick --explicit-cpu-mode -q
python scripts/testing/run_cpu_regression.py --tier core --explicit-cpu-mode -q
python scripts/testing/run_cpu_regression.py --tier tooling --explicit-cpu-mode -q
python scripts/testing/run_cpu_regression.py --tier full --explicit-cpu-mode -q
```

Quick is a subset of core. Core and tooling partition the test modules; their
union is full. Run full before accepting a release. Optional-dependency skips
are reported, not treated as verified behavior.

To run a whole test directory by type:

```sh
python scripts/testing/run_cpu_regression.py --explicit-cpu-mode -q tests/numerical
```

Types include Unit, Integration, End-to-end, CLI, Numerical, Resilience,
Packaging, and Tooling. Types describe verification responsibility; suites
describe execution workflows.

The CPU regression runner hides CUDA and fails if a test tries to initialize
it. CPU tests use small local fixtures; they do not train the full model or
download datasets. For GPU tests, explicitly opt in with a CUDA-enabled
environment and visible GPU:

```sh
python -m pytest --run-gpu -m gpu tests/resilience/test_checkpoint_resume_correctness.py tests/integration/training/test_training_runtime.py tests/numerical/test_hellaswag_optimized.py
```

The managed runner supports separate CPU/GPU phases:

```sh
python scripts/testing/run_tests.py --tier full --compute cpu+gpu
python scripts/testing/run_tests.py --type Numerical --compute gpu
```

GPU tests do not substitute for CPU checks, and CPU mocks do not validate CUDA
kernels or performance. Ordinary GPU tests use one GPU; two-GPU experiments
belong to the reproduction workflows.

## Why mutation testing is included

Mutation testing was added after the original educational model-building work.
While using AI coding agents on additional tasks, I became interested in how
to assess code that can be generated faster than a person can review it,
especially when tests may also be AI-generated. Mutation testing asks a more
limited question: do selected tests detect specific small changes to the code?

Here it is an optional experiment in test strength, not the project's main
purpose and not a proof of code correctness or AI trustworthiness. The first
corrected baseline and the follow-up used the same code and had 4,386 mutants
each; tests were strengthened between runs:

| Same-code campaign | Mutants | Detected | Survived | No associated tests | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corrected baseline | 4,386 | 3,177 | 1,033 | 157 | 19 |
| After test strengthening | 4,386 | 3,814 | 407 | 147 | 18 |
| Change | 0 | +637 | -626 | -10 | -1 |

The corrected baseline was CPU-only and completed clean-test and forced-failure
controls. A prior 248-survivor report for this inventory had a shared temporary-
directory isolation defect; it is superseded and must not be used to claim that
the initial tests were stronger. The comparison above holds the source snapshot
constant while the tests changed; both runs generated the same number of
mutants. The follow-up's release-local outcome summary is in the
[mutation-testing guide](MUTATION_TESTING.md); its full fingerprints are not
included in this documentation set.

“No associated tests” means no test was associated within the selected mutation
scope, not that no public test exercises the code. Timeouts remain unresolved,
not detections. The lower survivor count does not mean every survivor is a bug:
some are equivalent or low-value changes, such as altered error-message text,
and require review. The comparison shows how this test suite's outcomes changed;
it does not establish that mutation testing can prove code correctness or AI
trustworthiness.

### Later campaign after test strengthening and Pydantic

Most test strengthening preceded the source revision that introduced
Pydantic-based YAML configuration. The completed staged CPU/GPU campaign below
uses the resulting code and strengthened tests:

| Campaign | Mutants | CPU detected | GPU detected | Combined survivors | Unresolved | Combined no-tests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Post-test-strengthening/Pydantic run | 4,239 | 3,831 | 2 | 392 | 14 | 0 |

It finished with exit code 0 and passed its clean-test and forced-failure
controls. It used mutmut 3.10.0, four CPU workers, serial GPU execution on
device 0, and a 16-mutant consistency sample. The recorded environment was
Linux, Python 3.12.3, and PyTorch 2.14.1+cu126.

The 14 unresolved outcomes are CPU-phase timeouts. The GPU phase separately
reported 201 mutants with no GPU-associated tests; these were not overall
no-tests outcomes because the CPU phase provided an associated test result.
They remain represented in the combined report as survivors or unresolved
outcomes.

Because it follows both test strengthening and a source revision, this staged
run cannot isolate the effect of either change. It is not part of the same-code,
test-only comparison above. The project still has no protocolized study
measuring whether mutation testing improves review or trust of AI-generated
code or tests. Workflows explored outside this repository are not included.
See the [mutation-testing guide](MUTATION_TESTING.md) for the workflow,
scope, and recorded outcomes.

### Reports and coverage

Managed test runs write offline reports under `test-results/tests/`, including
run metadata, logs, JUnit results, and separate CPU/GPU evidence when
applicable. Open `test-results/tests/index.html` for the latest test report;
earlier runs remain under `test-results/tests/runs/`.

Use the full suite for the primary global coverage measurement:

```sh
python scripts/testing/run_tests.py --tier full --compute cpu --coverage
```

Partial suite/type coverage is diagnostic only. Coverage measures the runtime
package; it does not certify CUDA execution. The dashboard is at
`test-results/coverage/index.html`. Rebuilding a saved report does not run tests
or verify current code:

```sh
python scripts/testing/run_tests.py --render-latest
```

For the legacy CPU dashboard:

```sh
python scripts/testing/run_cpu_regression.py --explicit-cpu-mode --coverage-dashboard -q -W error
```

Use a separate CPU-wheel environment on Windows if a CUDA-enabled PyTorch build
causes native faults during CPU-only backward operations. GPU verification
still requires an explicit GPU run.

### Windows CPU-test compatibility

On some Windows systems, a CUDA-enabled PyTorch build can encounter a native
driver fault during CPU-only backward operations. A generic access violation
does not prove NVIDIA caused the fault. The preferred isolation is a separate
CPU-wheel environment, selected with **Environment: Set CPU test interpreter**;
GPU phases continue to use the normal CUDA environment.

There is also an experimental, opt-in workaround for the observed NVIDIA driver
unload issue. It keeps the active installed `nvdxgdmal64.dll` loaded until each
CPU test process exits; it does not change the PyTorch installation or fix the
driver. In the terminal menu, choose **Tests → Windows compatibility → Enable**,
**Status**, or **Disable**. The equivalent commands are:

```sh
python scripts/task_runner.py Tests "Windows compatibility" Enable
python scripts/task_runner.py Tests "Windows compatibility" Status
python scripts/task_runner.py Tests "Windows compatibility" Disable
```

Enable validates the installed driver DLL and saves the opt-in locally in the
ignored `.vscode/test-compatibility.json` file. Subsequent CPU test runs apply
it before importing PyTorch; GPU phases do not. Re-enable after changing the
driver. Enabling does not rerun or replace an earlier test result. The workaround
is disabled by default; do not use a downloaded DLL or an arbitrary DriverStore
copy.

### Continuous integration

GitHub Actions runs CPU verification from
`.github/workflows/cpu-tests.yml`. Pull requests run quick checks, then core and
tooling in parallel. Pushes to `main` and version tags also run the full suite
in one process; manual runs include the full suite. A failed prerequisite
blocks dependent jobs.

The CI matrix is a focused compatibility sample, not a promise that every
dependency combination is tested. The package job builds wheel and source
archives, installs each into a clean environment, checks installed commands,
and runs a tiny CPU pipeline. CI does not publish releases or use GPUs.

## Build distributions

Build a source distribution:

```sh
python scripts/packaging/build_release.py --sdist
```

Build both the source distribution and wheel with:

```sh
python scripts/packaging/build_release.py
```

Existing outputs are preserved unless `--overwrite` is passed; alternatively,
choose a fresh `--outdir`. To create a ZIP of committed repository files:

```sh
python scripts/packaging/build_release.py --repository-zip
```

The repository ZIP excludes uncommitted changes. Review tracked files before
publishing; the command does not create or upload anything.

The installed-package smoke check installs an archive into a clean environment
and runs a small CPU workflow. It requires package-index access:

```sh
python scripts/packaging/smoke_installed.py --artifact dist/decoder_lab-0.1.0-py3-none-any.whl --work /tmp/decoderlab-wheel-smoke --report test-results/packages/wheel.json
```

Use a new work directory for each run. On Windows, use a local temporary path.

## Other contributor references

- [Architecture](ARCHITECTURE.md)
- [Reproducing experiments](REPRODUCING.md)
- [Mutation testing](MUTATION_TESTING.md)
- [Results and verified environments](RESULTS.md)
- [Model card](MODEL_CARD.md)
