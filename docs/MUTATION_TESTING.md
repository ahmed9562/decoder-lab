# Mutation testing

Mutation testing changes small pieces of implementation and reruns the associated
tests. A failing test detects a mutation; a survivor needs review. Some survivors
expose missing assertions, while others preserve the supported behavior.

This developer workflow uses **mutmut 3.10.0** directly. It does not generate its
own mutations or replace native outcomes with a separate verdict database.

## Setup and execution

Use a checkout or extracted source distribution. Mutation execution is supported
on **Linux and WSL2 only**. Native Windows remains supported for ordinary project
use and tests. The installed wheel contains the runtime package, not these
developer scripts.

### Managed VS Code workflow

On Windows, install WSL2 if necessary (`wsl --install` from an administrator
terminal), complete its initial Linux account setup, and ensure the distribution
has Python 3.10+. OS installation/reboots and account creation remain explicit
user steps; tasks do not enable Windows features or add Python repositories.

1. Run **Mutation: Setup Linux environment** and choose **CPU**, or **CUDA 12.6**
   for staged CPU/GPU campaigns. The next prompt accepts an installed **Linux**
   Python executable; blank reuses the saved selection or the default interpreter.
   Setup displays its version and path before proceeding. On Ubuntu/Debian,
   missing venv support is installed through apt with visible `sudo` prompts.
   Setup then downloads dependencies into a Linux venv.
   CUDA execution also requires a compatible GPU and Windows/Linux driver.
2. Run **Mutation: New campaign**, then **Mutation → Run or resume**. Managed
   creation checks the current dependency fingerprint and reuses a compatible
   environment, or installs a new one before freezing the campaign. Existing
   environments and campaigns are not upgraded in place. Once Linux prerequisites
   are installed, explicit environment setup is optional preparation.
3. Use **Mutation → Status** or **Select campaign** to change the saved selection.
4. **Export report** copies an offline report back into this checkout. Runs also
   export available reports on completion, including partial reports after failure.

These tasks work from the existing Windows checkout. They invoke WSL2 directly;
no VS Code WSL extension or Linux copy of the editor is required. Native Linux
tasks use the same managed setup without the WSL transport. A saved task Python
override chooses the launcher, not the Linux campaign interpreter.

System prerequisite installation inherits the terminal for `sudo` authentication.
Credentials are never piped or logged. Full apt output, commands and exit status
are retained under `test-results/tasks/<id>/`, with the log path printed before
installation. Authentication or package-manager failure stops environment setup.
Unsupported distributions receive manual prerequisite instructions.

The managed layout is:

```text
Linux: ~/.local/share/decoderlab-mutation/<project-key>/
  environments/                  reusable, fingerprinted Linux environments
  sources/                       immutable checkout snapshots
  mutation/campaigns/<id>/        frozen tests/source, native caches and logs
  mutation/selected.json          saved Linux selection
  campaign-environments/<id>.json exact environment/source used on resume
  maintenance/environment-cleanup/ saved cleanup previews

Windows/project: test-results/mutation/reports/<id>/export-<status>-<fingerprint>/
  report/index.html
  snapshot/.../report/            linked phase reports for staged campaigns
  WSL_PROVENANCE.json
  EXPORT.json
```

Campaigns and environments stay on the Linux filesystem, not `/mnt/c`. Report
exports are separate snapshots and never replace older exports. Unchanged report
content and execution state reuse the same export; changed results create a new
snapshot. The fingerprint includes linked phase reports. `EXPORT.json` records
file hashes and a `partial` or `complete` label. Complete means execution finished
successfully, not that every mutant was detected or every outcome resolved.
Each campaign's `latest.json` and the global
`test-results/mutation/reports/latest.json` point to the selected export and carry
its fingerprint and status. Historical exports remain unchanged. Native outcomes
remain authoritative; an exported report may be incomplete when its run failed.

Environment setup reuses an unchanged dependency profile. A new dependency
declaration, Python/platform fingerprint or CPU/CUDA profile creates a different
environment. An environment used by an existing campaign is not upgraded on
resume. Source/test edits create a new source snapshot for the next campaign;
resume keeps the original workload. The controller runs from a fresh immutable
snapshot while using the recorded compatible Python environment. It never edits
campaign source, tests or native caches to upgrade them. Export provenance records
that controller snapshot separately. Keep an existing environment unchanged while
in use.

### Environment status and cleanup

In the terminal launcher, use **Mutation → Environment → Status** to see each
environment's estimated size, profile, Python version and referencing campaigns.
**Cleanup → Preview** lists unused candidates and returns a saved preview token.
**Cleanup → Apply reviewed plan** accepts that token and asks for confirmation.
Equivalent VS Code tasks are available. Direct CLI use is noninteractive:

```text
python scripts/mutation/wsl.py env-status
python scripts/mutation/wsl.py env-cleanup
python scripts/mutation/wsl.py env-cleanup --apply PREVIEW_TOKEN
```

Preview does not delete anything. Apply checks references and candidate metadata
again under the same workspace lock used by environment setup and campaign
creation. Environments referenced by any campaign, including completed campaigns,
and the selected default environment are protected. Changed candidates are
skipped. Unknown campaign provenance or malformed records block deletion until
reviewed; unrecognized directories are never cleanup candidates. No campaign,
native cache or source snapshot is deleted by environment cleanup. Sizes are
estimates and exclude files reached through symlinks.

Resume keeps its recorded environment. If its packages have been modified,
verification fails rather than silently changing the experiment's dependencies.

The default WSL distribution is used unless configured explicitly:

```powershell
python scripts/mutation/wsl.py --distribution Ubuntu env-setup --profile cpu
python scripts/mutation/wsl.py --distribution Ubuntu --python /usr/bin/python3.14 env-setup --profile cpu
```

A successful setup saves distribution and Linux interpreter preferences in the
ignored local
`.vscode/mutation-wsl.json`. **Linux environment status** verifies the saved
environment. Full task output is logged under `test-results/tasks/<id>/`; its
path is printed before execution starts. Native run logs stay in the campaign.
An interpreter override must already be installed in Linux and have compatible
PyTorch wheels for the selected CPU/CUDA profile. It is not a Windows
`python.exe` path. Use `--python python3` to select the distribution default again.
Changing setup's interpreter creates a different environment fingerprint; resume
continues using the campaign's original interpreter/environment.
The selection is saved after prerequisite checks succeed, even if a later pip
installation fails, so a retry uses the same Linux distribution and interpreter.

Existing native Windows campaigns, caches and reports are left in place.
They cannot be resumed as Linux campaigns because their frozen platform and
environment differ. Their direct `status` and `report` commands remain available;
create a new Linux campaign for execution. Existing internal WSL workspaces are
also untouched and are not automatically imported into this managed store.

### Direct Linux workflow

Create and activate an environment using the
[shell-specific setup](QUICKSTART.md#1-create-a-python-environment). Install
PyTorch using the [CPU path for your system](GUIDE.md#choose-a-compute-backend),
then the optional tools:

```sh
python -m pip install -e ".[mutation]"
python scripts/mutation/mutation_testing.py new --name baseline --workers 2
python scripts/mutation/mutation_testing.py run
```

For WSL, run these commands inside the Linux environment; the public tasks do not
launch WSL automatically. Do not replace an existing training environment's
PyTorch installation just for mutation testing; use a separate environment when
needed. The mutation extra is not a runtime dependency.

In VS Code, choose **Decoder Lab: Mutation**, then select the operation in the
native dropdown. **Decoder Lab: Mutation: New campaign** asks for worker count,
creates a unique campaign and selects it. **Mutation: Select campaign** accepts
an existing ID or legacy `.mutation` path in a native text prompt. Use
**Mutation → Status** to list IDs first. Built-in VS Code task inputs cannot
populate a dynamic campaign list without an extension; no extension is required
here. Subsequent mutation tasks use the saved selection.

| Operation | Direct command | Purpose |
| --- | --- | --- |
| New campaign | `python scripts/mutation/mutation_testing.py new --name baseline` | Freeze and select a fresh campaign; existing campaigns are never overwritten. |
| Select campaign | `python scripts/mutation/mutation_testing.py select baseline` | Remember an existing campaign for subsequent operations. |
| Status | `python scripts/mutation/mutation_testing.py status` | List campaign IDs, kinds, execution states and selection. |
| Run or resume | `python scripts/mutation/mutation_testing.py run` | Run the complete scope, or continue its native cache. |
| Inspect survivors | `python scripts/mutation/mutation_testing.py inspect` | Ordinary browser, or the saved combined report for a staged campaign. |
| Export report | `python scripts/mutation/mutation_testing.py report` | Export available native outcomes and diffs without running mutants. |

Console progress and logs are available during execution. After execution, open
`test-results/mutation/campaigns/<id>/report/index.html` directly in a browser.
It works offline, with outcome
filtering, search, exact diffs and native test associations. `results.json` contains
raw native exit codes, counts and source/test/environment fingerprints. Reports
are static snapshots, not a live dashboard. Unchanged exports are reused rather
than overwritten, so an open viewer does not require replacing its HTML file.

No mutation score threshold is imposed. Inspect no-tests, timeouts, crashes and
tool errors separately; they are not confirmed detections. Incomplete runs are
marked incomplete. An empty inventory does not count as a successful assessment.

## Campaign storage and resume

```text
test-results/mutation/
  selected.json
  campaigns/
    baseline/
      src/, tests/, scripts/, configs/
      pyproject.toml
      plan.json, plan.sha256
      mutants/
      run.log, execution.json
      diffs.json, associations.json
      report/index.html
      report/results.json
    stronger-tests/
      REVALIDATION.json
      ...same independent workspace structure
```

Each campaign owns its frozen source/test snapshot, native cache, logs and
report. Revalidation children are separate sibling workspaces with explicit
parent identity; adding a child never changes its parent. All generated material
is ignored by Git and excluded from release archives. The working checkout is
never mutated. Subsequent checkout edits do not change a frozen campaign.

Direct CLI campaigns use the active Python environment rather than installing dependencies
again. Its Python/platform/package fingerprint is checked on resume and before
child creation. Keep that environment stable during a run. Selecting a campaign
does not switch interpreters; select its compatible environment in VS Code too.

Run/resume verifies completed native outcomes before declaring an already
completed campaign a no-op. It does not rerun baselines or mutations in that
case. For an explicit unmutated check, use **Mutation > Advanced > Check frozen
baselines** or `python scripts/mutation/mutation_testing.py check-baselines`.
This may execute GPU tests for GPU campaigns. Diagnostics are written outside
the frozen campaign and exported back to the project by the WSL workflow.

Run the same command to resume. Changing frozen files or the recorded Python,
platform or installed-package versions is rejected. Restore that environment or
start fresh; do not copy cached verdicts into a changed snapshot.

For fresh source/tests or a different environment, create another campaign:

```sh
python scripts/mutation/mutation_testing.py new --name next --workers 2
python scripts/mutation/mutation_testing.py run
python scripts/mutation/mutation_testing.py select baseline
python scripts/mutation/mutation_testing.py report
```

The workspace lock prevents concurrent commands from writing the same cache.
Interrupting a run preserves native state. If the process is forcibly terminated,
the OS releases lock ownership when the owning process exits. The `.lock` file
remains and does not prevent resume; do not delete it to bypass an active lock.
Stop the complete task/process tree before resuming after forced termination.
Native subprocesses enable Python's fault handler; a native failure can still
exit without a Python traceback. The Windows compatibility task applies to
ordinary native Windows tests; it is not needed for Linux CPU mutation execution.
Campaign subprocesses disable Python bytecode writes. Existing generated
`__pycache__` directories in copied source/test folders are preserved under the
phase workspace's `.bytecode/` directory, with a path map. This keeps generated
bytecode out of copied source/test folders; source files and native mutation
outcomes are unchanged.
Selection is a small local pointer,
not a replacement for native mutation state. Concurrent campaigns have separate
locks/caches; changing selection does not redirect an already running process.

Legacy `.mutation*` direct-child workspaces remain supported in place. Select
them by path, or use explicit `--work .mutation-old` before the command to bypass
selection. The original `setup` command retains its non-overwriting behavior;
without a saved selection or explicit path it targets `.mutation/`. No automatic
migration or cache deletion is performed.

## Survivor revalidation

After strengthening tests, select a completed parent and prepare a child:

```sh
python scripts/mutation/mutation_testing.py select baseline
python scripts/mutation/mutation_testing.py revalidate --name stronger-tests --prepare-only
python scripts/mutation/mutation_testing.py run
python scripts/mutation/mutation_testing.py report
```

In VS Code, use **Mutation: Advanced → Prepare survivor revalidation**, then
**Mutation → Run or resume**. Preparation selects the new child automatically.
Without `--prepare-only`, the CLI also starts its targeted run immediately.

The production source must match the parent's fingerprint exactly; the parent
must have finished successfully with recorded native outcomes. The child uses
the parent's mutation scope/test-module selection and compatible environment,
but freezes the current tests and helpers. Missing selected modules are rejected.
Source changes require a full new campaign rather than survivor revalidation.

Children start with **fresh native state**. The public workflow does not copy
parent caches or trust test-change invalidation of imported fixtures/helpers.
Mutmut recomputes test statistics and receives the parent survivor IDs,
in batches of up to 100. Staged children also run a separate CPU control sample;
those controls are excluded from survivor totals.
Live progress labels controls and targeted survivors separately, with selected
counts for each execution phase. The separate native-inventory line describes
all generated mutants, including intentionally unselected mutants. Its remaining
count is not the revalidation workload. Full native output remains in each
phase's `run.log`.

Resume reuses the child's own
results and runs pending
targets. It never silently turns a child into a full campaign.

The child report records parent identity, test fingerprints, changed test files,
cache policy and transitions: **SURVIVED → KILLED**, **SURVIVED → SURVIVED**,
**STALE** (missing/different mutation definition) and **NOT_REVALIDATED**
(no definitive killed/survived native outcome). Timeouts and tool errors retain
their native codes; they do not count as kills. A successful native process can
still yield an incomplete child report. This is survivor-only evidence, never
a recomputed full-campaign mutation score. A parent with no survivors produces
an explicit empty-target revalidation rather than running the full scope.

Keep the parent unchanged while its children execute; integrity checks run at
staging and execution boundaries. Revalidation provenance is fingerprinted too.
Interrupted or failed staging cannot be selected or executed as a full campaign.
Historical path-migration tools, human risk classifications, campaign comparison
dashboards and remote notebook orchestration remain outside this public workflow.

## Scope and safeguards

`configs/mutation.json` explicitly assigns runtime files to five groups and
selects the regression modules that exercise them. Setup rejects duplicate source
assignments, missing/escaping paths and CLI/configuration mutation targets.

| Group | Contracts |
| --- | --- |
| Sampling/data | Token integrity, sequential/random sampling, preloading and consumed-only prefetch progress. |
| Model/generation | Model operations, generation controls and sampling. |
| Checkpoint/resume | Safe and atomic artifacts, identities, RNG persistence, reconstruction and overrides. |
| Training accounting | Scheduling, update/token counters, precision and distributed routing. |
| Evaluation | Validation and HellaSwag likelihood scoring. |

All generated mutations in this scope are eligible; there is no prefix cap or
covered-line-only filter. CLI/configuration source and experiment tooling are
outside this mutation scope. Their ordinary regression tests remain available.
Some selected config tests also protect runtime override propagation.

By default the subprocess hides CUDA, selects CPU distributed mode, disables
unrelated pytest
plugins and replaces checkout-specific Python paths. A pytest guard verifies that
`decoderlab` comes from the frozen source or its native mutated copy, then forbids
CUDA initialization. GPU-marked tests remain disabled in this default profile.
CPU campaigns default to forkserver on Linux/WSL2. Native Windows execution is
not supported; GPU phases use spawn.
Parallel workers do not share a fixed pytest temporary directory.

For an explicitly GPU-enabled campaign on Linux with CUDA-enabled PyTorch:

```sh
python -m pytest -m gpu --run-gpu
python scripts/mutation/mutation_testing.py new --name cuda-baseline --workers 1 --compute cpu+gpu
python scripts/mutation/mutation_testing.py run
```

The optional `cpu+gpu` profile freezes `--run-gpu` into native pytest arguments,
requires one worker and spawn isolation, and retains the frozen-package origin
check. Both CPU tests and opt-in GPU tests are eligible for native test selection.
The profile cannot change on resume; legacy campaigns remain CPU-only. Revalidation
inherits its parent's profile. This execution path requires hardware verification;
CPU workflow tests alone do not verify GPU mutation execution. A single-GPU pytest
profile does not replace the two-GPU reproduction checks.

`gpu_compile_preflight` in `configs/mutation.json` lists compiler tests that run
first against frozen, uninstrumented source. The compiled CUDA test retains
`fullgraph=True` and its numerical assertions. Mutmut 3.10.0 inserts ContextVar
trampolines that the observed Dynamo compiler cannot trace, so this test is
explicitly deselected only inside native mutation execution. Other GPU tests
remain eligible. No compiled-graph mutation coverage is claimed.

Each run/resume records the separate preflight command, log, JUnit outcome and
exit code under `gpu-preflight/attempt-*`. Failure blocks native mutation
execution; hardware-dependent skips are recorded as skips. These results appear
separately in the HTML/JSON report and never contribute to killed/survived counts.
Campaigns created before this policy must be preserved and replaced with a fresh
GPU campaign rather than editing their frozen plans or native cache.

`support_files` explicitly lists Python helpers needed by selected tests outside
the standard source/tests/scripts/configs snapshot. They are copied and hashed
into the frozen campaign, then copied by native mutmut into its working tree.
They are not added to the mutation scope. Changes, missing helpers and added
unregistered files in their frozen folders invalidate verification. The HellaSwag
reference-policy helper is included through this registry; tests do not fall back
to the developer checkout.

CPU routing checks do not certify GPU arithmetic, fused optimizer throughput,
compiled CUDA graphs or two-GPU resume. Those remain separate hardware checks.

## Parallel CPU, serial GPU campaigns

For new CPU+GPU assessments, prefer the staged profile. Existing `cpu` and
`cpu+gpu` campaigns and their resume commands remain supported unchanged.

```sh
python scripts/mutation/mutation_testing.py new --name staged-baseline --compute staged --workers 4 --gpu-device 0 --consistency-sample 16
python scripts/mutation/mutation_testing.py run
python scripts/mutation/mutation_testing.py report
```

The stages run sequentially:

1. Freeze source, tests, configuration and environment; generate native mutations.
2. Pass the unmutated CPU baseline. Compare a deterministic sample of up to 16
   mutants using one CPU worker versus the selected worker count. A discrepancy,
   abnormal outcome or entirely untested sample blocks the full run.
3. Run all CPU-compatible tests with forkserver on Linux/WSL2.
4. Pass the unmutated GPU baseline, including the separate compiler check. Run
   GPU-required tests against CPU survivors, no-tests and unresolved mutants,
   using one spawned worker on the selected GPU. Verify identical native mutant
   IDs, source paths and exact diffs before executing any GPU candidates.
5. Export native phase reports and a combined interpretation. Timeouts, crashes
   and tool errors remain unresolved. No cached CPU verdict is copied into GPU
   state. Native clean-test and forced-failure controls remain enabled.

The VS Code **Mutation: New campaign** worker dropdown includes
**4 CPU workers + serial GPU**. It selects this profile with GPU device 0 and the
16-mutant control sample. Use the CLI to configure other values.

`--gpu-device` is an index within the currently visible CUDA devices; the selected
device is frozen into the GPU phase's `CUDA_VISIBLE_DEVICES`. CPU subprocesses
always hide CUDA. Install a CUDA-enabled PyTorch build before freezing a staged
campaign, even if running its CPU phase first.

```sh
python scripts/mutation/mutation_testing.py run --phase cpu
python scripts/mutation/mutation_testing.py run --phase gpu
```

The GPU-only command requires a complete CPU phase; it does not skip the GPU
baseline. Resume keeps completed native verdicts and only submits pending GPU
candidates. A CPU-only completion is explicitly marked `cpu finished`, not a
completed CPU+GPU assessment. A sampled consistency check is not proof that all
mutants are independent of concurrency. Independently revalidating suspicious
detections is deferred; a native detection is not labeled a confirmed kill.

```text
test-results/mutation/campaigns/staged-baseline/
  plan.json, plan.sha256, execution.json
  inventory.json, controls.json, gpu-candidates.json
  snapshot/                         # pristine frozen inputs
    src/, tests/, scripts/, configs/, pyproject.toml
    .mutation-cpu/                  # own snapshot, mutants/, logs, native report
    .mutation-cpu-one/              # independent consistency-control cache
    .mutation-gpu/                  # own GPU-only associations and native cache
  report/index.html                # combined offline entry point
  report/results.json
```

Do not invoke phase workspaces concurrently with their coordinator. Workspace
locks reject concurrent writes. Staged parents support survivor-child
revalidation: a new sibling snapshot runs updated CPU tests against previous
combined survivors, then serial GPU tests against remaining candidates. Its
native caches are fresh. A separate CPU worker-control sample checks consistency
without contributing to survivor totals. Unchanged source and a compatible
recorded environment are required; the parent must be complete and inactive.
The parent, including its reports and phase caches, remains unchanged. Empty
survivor scopes perform no mutation or GPU work.

The child report shows SURVIVED → KILLED, SURVIVED → SURVIVED, STALE and
NOT_REVALIDATED transitions with parent and test provenance. Native no-tests,
timeouts and tool failures remain distinct and are never credited as detections.
CPU fixtures validate orchestration only; hardware execution still needs
verification on the target CUDA system.

**Inspect survivors** offers the saved combined report and CPU/GPU native phase
browsers in the terminal launcher. The VS Code task has an inspection selector:
`auto`, `report`, `cpu` or `gpu`. Direct CLI examples:

```sh
python scripts/mutation/mutation_testing.py inspect --phase report
python scripts/mutation/mutation_testing.py inspect --phase cpu
python scripts/mutation/mutation_testing.py inspect --phase gpu
```

A native browser holds the coordinator and selected phase locks. Native browsing
and child creation are blocked while a campaign is active. Saved reports remain
viewable without opening the live native cache; they reflect their saved state,
not live progress. The WSL workflow opens an exported copy in the host browser.

## Interpreting the reviewed results

One completed CPU run generated **4,386 mutations**: **3,814 detected**, **407
survived**, **18 timed out** and **147 had no associated tests**. Later test
strengthening detected **seven selected medium-risk survivors** in a separate
native run. These targeted results are not a recomputed full-run score.

The review distinguished UTF-8 portability and optimizer-selection contracts from
diagnostic spelling, redundant guards and equivalent defaults. For example,
`ensure_ascii=None` and `False` produce the same JSON behavior; asserting their
argument spelling would not improve correctness.

The counts above describe a completed CPU campaign for a specific source/test
snapshot and selected mutation scope. They are historical outcomes, not
reusable verdicts or a claim about future checkouts. The release does not include
a separate aggregate campaign-results JSON; no-tests records and unresolved
timeouts remain explicit in the summary above.

## Interrupting and resuming

Press Ctrl+C once and allow cleanup to finish. The controller stops its native
worker groups, records interrupted execution, and the WSL bridge exports any
available partial report before returning **130 (interrupted)**. The launcher
returns to its menu. Completed native outcomes remain in the campaign's cache;
resume the same campaign to continue pending work.

Windows communicates cancellation through a unique request under
`test-results/mutation/control/`; the Linux bridge removes the request after
cleanup and export. The task wrapper keeps draining output during cleanup.
Unresponsive children are terminated after bounded grace periods. Forced
terminal closure, process termination or machine shutdown cannot guarantee a
final report export; retained native outcomes remain the recovery evidence.
An in-flight mutant without a recorded outcome is not counted as completed.

GitHub Actions offers a **manual-only Mutation testing workflow**. It retains the
offline report and logs; it does not run on each pull request or enforce a score
gate.
