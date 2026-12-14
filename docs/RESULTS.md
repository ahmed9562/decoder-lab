# Results

Training records, GPU experiments and reproducible measurement methods.
Supporting CSV/JSON exports are in [data](data/). Public exports omit calendar
timestamps and normalize report/source identifiers; numerical measurements,
record order and artifact digests are preserved. Original records are retained
privately. Fixed packaging timestamps do not describe project events.

## Completed training

| Measurement | Final value |
| --- | ---: |
| Consumed training tokens | 10,000,007,168 |
| Evaluated training loss | 3.042383 |
| Validation loss / perplexity | 3.088591 / 21.9461 |
| HellaSwag accuracy | 30.1534% |
| HellaSwag normalized accuracy | 34.6644% |

![Training results](assets/training-results.png)

The run spans nine sessions and 50 evaluations. Training loss is
evaluation-sampled, not live batch loss. The final model was selected by
validation loss. [Loss](data/final_run/losses.csv),
[HellaSwag](data/final_run/hellaswag.csv),
[learning rate](data/final_run/learning_rate.csv) and
[training configuration](../configs/final_run.yaml).

## Text completion

Two same-prompt examples from the
[sample export](data/generation/samples.csv) illustrate a readable sampled
continuation and greedy paragraph repetition. They were selected
from six educational/expository prompts, each evaluated greedily and with two
sampling seeds: 18 recorded 128-token continuations on the final checkpoint.
This is a qualitative illustration, not a factuality or general quality score.
The prompts fit the training domain; their presence in training is unverified.
All outputs, including factual mistakes and repetitions, remain available in the
[unedited sample export](data/generation/samples.csv), with
[token IDs](data/generation/samples.json) and
[settings/provenance](data/generation/samples_methods.json).

## HellaSwag protocol

Zero-shot, four-choice evaluation over all **10,042 validation examples**.
Prompt and space-prefixed ending are encoded separately; only ending-token
likelihood is scored. Accuracy selects the largest summed log likelihood;
normalized accuracy divides by cleaned-ending character count. Overlong
sequences use sliding context.

This denominator matches `acc_norm` in the pinned harness, not a separate
token-normalized metric. Its
[multiple-choice scorer](https://github.com/EleutherAI/lm-evaluation-harness/blob/d6de81643928d653435c431bae19945d41d32520/lm_eval/api/task.py#L1379-L1398)
uses the length of each choice string; the
[HellaSwag preprocessing](https://github.com/EleutherAI/lm-evaluation-harness/blob/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/hellaswag/utils.py#L13-L20)
provides cleaned ending strings. The normalization excludes the space prefixed
for likelihood tokenization. The archived harness result reports the same
`acc_norm`: **34.6644%**. This specifies the pinned convention rather than
assuming every evaluator uses the same denominator.

Reevaluating the unchanged final weights reproduced both scores. All **40,168
choice likelihoods** agreed with a native adapter to the pinned LM Evaluation
Harness within absolute tolerance 0.001 (maximum difference 0.0001297). Every
choice had matching tokenization and fit context. This does not establish
equivalence for overlong or differently tokenized inputs; the adapter is not
HFLM. [Protocol and parity details](data/performance/methods.json).

## Comparison with other base models

DecoderLab reaches **34.66% normalized HellaSwag accuracy**, close to the
similarly sized FineWeb-Edu models GPT-2 Muon and taby-mm. It exceeds GPT-2 Small,
OPT-125M, GPT-Neo-125M and Pythia-160M on both reported metrics; SmolLM2-135M
scores higher on both. These are measurements under one shared evaluation
protocol, not scores copied from model cards.

![Common-protocol HellaSwag comparison](assets/model-comparison.png)

| Model | Parameters | Accuracy | Normalized accuracy |
| --- | ---: | ---: | ---: |
| **DecoderLab** | **123.6M** | **30.15%** | **34.66%** |
| [GPT-2 Muon](https://huggingface.co/muteptr/gpt2-muon-124m) | 124.4M | 30.72% | 34.13% |
| [taby-mm](https://huggingface.co/ravit21/taby-mm) | 124.4M | 30.85% | 34.53% |
| [GPT-2 Small](https://huggingface.co/openai-community/gpt2) | 124.4M | 28.92% | 31.14% |
| [OPT-125M](https://huggingface.co/facebook/opt-125m) | 125.2M | 29.20% | 31.35% |
| [GPT-Neo-125M](https://huggingface.co/EleutherAI/gpt-neo-125m) | 125.2M | 28.67% | 30.40% |
| [Pythia-160M](https://huggingface.co/EleutherAI/pythia-160m) | 162.3M | 28.38% | 30.27% |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 134.5M | 35.52% | 43.12% |

**Shared protocol:** all eight checkpoints use the pinned LM Evaluation Harness
HFLM scorer, their native tokenizers, FP32, batch size one, zero-shot prompts and
a 1,024-token context cap. All 10,042 validation questions are included; no choice
exceeds the cap. No BOS token or chat template is added. DecoderLab uses a thin
adapter exposing its native forward logits to HFLM; it does not use the project's
HellaSwag scorer for this comparison. Normalized accuracy follows the pinned
character-count convention described above. Different evaluation protocols can
produce different model-card scores.

The small normalized-score differences against Muon and taby-mm are not
conclusive advantages: paired question-bootstrap 95% intervals for DecoderLab
minus each are **[-0.06, +1.15]** and **[-0.49, +0.74] percentage points**.
Both peers have slightly higher raw accuracy. The intervals are exploratory,
without multiple-comparison adjustment, and do not measure training-seed
variability or establish statistical equivalence.

Training budgets provide context rather than a controlled efficiency comparison.
DecoderLab consumed 10B tokens; Muon and taby-mm report 10B and 14.94B FineWeb-Edu
tokens. The broader references use different mixtures and budgets: GPT-Neo and
Pythia report approximately 300B tokens, and SmolLM2 reports 2T. GPT-2's cumulative
budget is unverified here; OPT's reported 180B-token corpus is not a verified
consumed-token count. Tokenizers, training recipes and data differ, and no
contamination audit was performed. One benchmark does not establish general
model quality or isolate an architectural advantage.

**Scoring check:** on 128 fixed questions per model, independent reduction of the
harness's actual forward logits agreed exactly at B1 and B4. Changing batch size
altered likelihoods, most noticeably for Pythia, but changed no answers in this
subset. This checks scoring under matched geometry, not universal batch
invariance; the published table consistently uses B1.

[Exact scores and correct-answer counts](data/model_comparison/scores.csv),
[paired intervals](data/model_comparison/paired_intervals.json) and
[checkpoint revisions, settings and diagnostic results](data/model_comparison/methods.json)
retain the compact evidence. The figure is reproducible from these exports;
external weights and datasets are not bundled. The final comparison runner is
included in the [reproduction workflow](REPRODUCING.md).

## Engineering measurements

Three studies cover execution speed, distributed scaling and architecture
trade-offs. They use separate measurements; throughput is not a model-quality
score. The released 10B-token model keeps its original architecture.

### Training performance

![Training throughput and monitoring overhead](assets/throughput.png)

Five repetitions on **two Kaggle Tesla T4 GPUs**, PyTorch 2.11.0+cu130. A
repetition is a group of fresh runs: one eager run, one compiled run, and one
run of each monitoring, prefetch, scaling and control configuration. Their order
is randomized.

**Paired comparison** means using runs from the same repetition: eager run 1
versus compiled run 1, then eager run 2 versus compiled run 2, and so on. Each
overhead column likewise compares its configuration with that repetition's
compiled baseline, using matching inputs and work.

Each trial starts from the same final weights with a fresh optimizer: 10
initialization attempts, 50 warmups and **200 measured attempts**. Two-GPU
settings are context 1,024, microbatch 8, accumulation 4 and FP16 autocast.
Global throughput is tokens divided by the maximum rank duration. Startup,
compilation, evaluation and checkpointing are excluded.

- Compiled median throughput: **30,901 tokens/s**, versus **22,342** eager.

- Median paired compiled speedup: **1.392×** (range 1.372–1.396×).

- Phase profiling, monitoring and prefetching show little median impact; a
  useful prefetch speedup was not established.

Each column shows an individual trial or paired comparison, with no averaging or
error bars. The reported median speedup is calculated from ratios within each
repetition. All measured updates applied successfully. Caches and operating
conditions were not fixed.

[Per-trial measurements](data/performance/benchmarks.csv),
[paired comparisons](data/performance/comparisons.json) and
[full methods](data/performance/methods.json). The complete replacement fifth
repetition is used after an initial budget interruption; partial observations
are excluded.

#### Profiling the training loop

The training loop includes live throughput, synchronized measurement windows,
CPU/CUDA phase timers and JSONL performance logging. Evaluation and HellaSwag
are included in loop profiling. Live throughput is an estimate;
nested/overlapping phase times are not an additive breakdown.

Nsight Systems captures succeeded in eager and compiled modes. Compiled
execution contains **1,120 GPU graph records** separate from individual kernels,
so kernel-only summaries omit much of its work. The timelines show unequal
computation time and longer NCCL intervals on the faster peer, consistent with
waiting. CPU synchronization overlaps GPU execution and is not entirely
removable overhead. These observations do not isolate the contribution of each
optimization. [Systems measurements](data/profiling/timeline_summary.csv).

A [follow-up GPU-balance study](#scaling) reproduced a single-card performance
gap on a fresh allocation, including with GPU-resident inputs. This supports
the interpretation that unequal compute progress contributes to longer NCCL
intervals on the faster peer. The operating-performance imbalance was measured;
its precise physical cause and the fraction of NCCL time spent waiting were
not isolated.

![Nsight Systems timeline: eager and compiled execution on both ranks](assets/systems-timeline.png)

Five warmed training attempts per capture; columns are ranks 0 and 1, rows are
eager and compiled (`reduce-overhead`) execution. Teal shows individual compute
kernels, purple CUDA graph execution envelopes, orange NCCL communication and
gray CPU CUDA synchronization calls. Rank 1 finishes computation earlier and
spends longer in NCCL, consistent with waiting for its peer. Purple envelopes
include internal work; gray CPU intervals overlap GPU execution. These durations
must not be added together. Each panel starts at its own rank's first measured
attempt; these profiled windows are diagnostic, not the throughput benchmark.

Nsight Compute was blocked by Kaggle counter permissions. No occupancy, roofline
or achieved-bandwidth result is reported.

### Scaling

![Scaling and allocation variability](assets/scaling.png)

Strong scaling holds global work constant: accumulation 8 on one GPU versus 4 on
two. Weak scaling holds work per GPU constant: accumulation 4 in both cases.
Efficiency is speedup divided by two.

| Single-card baseline | Strong efficiency | Weak efficiency |
| --- | ---: | ---: |
| GPU 0, slower card; repetitions 1, 3, 5 | 95.8–96.9% | 96.1–97.5% |
| GPU 1, faster card; repetitions 2, 4 | 81.5–82.4% | 82.1–83.1% |

For example, **Repeat 2 / GPU 1** means that repetition uses GPU 1 alone as the
reference for the two-GPU run. In strong scaling it measured 18,954 versus
30,901 tokens/s: efficiency is `30,901 / (2 × 18,954) = 81.5%`. Strong and weak
columns are separate comparisons. The faster single-card baseline produces lower
two-GPU efficiency. These ranges describe this allocation, not a
hardware-independent scaling guarantee.

A fresh allocation reproduced an approximately **8% single-card gap**, with GPU
0 faster instead. The gap persisted with identical GPU-resident batches. The
slower card showed lower sampled SM clocks; reversing DDP ranks produced
overlapping throughput ranges. This supports allocation-dependent operating
performance, but the precise cause was not isolated. The follow-up is a separate
experiment with three repetitions and 100 measured attempts.
[Measurements](data/gpu_balance/throughput.csv) and
[diagnostic methods](data/gpu_balance/methods.json).

### Architecture trade-offs

Can architectural choices explain the external GPT2 implementation's throughput
advantage? Individual native layer replacements were measured first, followed
by a separate allocation comparing the combined configurations.

![Individual architecture changes and combined configurations](assets/architecture-throughput.png)

Each column is one repetition; black markers show medians. The two panels are
separate studies: percentages use that study's own unchanged baseline.

| Change from Decoder Lab | Individual throughput effect |
| --- | ---: |
| Learned positions instead of RoPE | +2.87% |
| GELU MLP instead of SwiGLU | +1.65% |
| Native vocabulary 50,304 instead of 50,257 | +1.00% |
| LayerNorm instead of RMSNorm | -0.08% |
| Trainable attention/MLP linear biases | -2.34% |

The follow-up tests the three individually positive changes together. It keeps
RMSNorm and bias-free linears. All-changes additionally uses LayerNorm and
trainable linear biases; it also follows external residual-projection
initialization scaling. These are complete configurations, not a separate
isolation of initialization effects.

| Configuration | Median global tokens/s | Median gain versus baseline |
| --- | ---: | ---: |
| Released architecture | 32,365 | baseline |
| Positive-only combination | 34,241 | +5.65% |
| All changes | 33,792 | +4.31% |
| External GPT2 | 33,725 | +4.20% |

Positive-only was fastest in all four repetitions: **1.38% faster than
all-changes** (range 1.19-1.84%) and **1.55% faster than external**
(range 1.34-1.82%). Gains are medians of within-repeat ratios, not ratios of
median throughput. All-changes and external were effectively close.

Both studies use fresh random models, two T4s, context 1,024, microbatch 16,
accumulation 16, FP16 AMP and `torch.compile(mode="default", fullgraph=True)`.
Each fresh process compiles one update, warms four, then times eight updates
including batch transfers, DDP, clipping and optimizer work. The individual
study has two repetitions; the combined study has four with balanced order.
All 32 jobs completed with matching input banks and zero timed skipped updates.
These settings differ from the earlier compilation/scaling study.

The external reference is the model definition from
[GPT2_124M_Model](https://github.com/Hrishikesh19032004/GPT2_124M_Model/tree/f8cb8c585e2f22930d8fd3916d257a92bf67692b),
run through the same benchmark loop. It is not a comparison of both
repositories' complete training scripts. CPU checks with mapped identical
weights verified all-changes/external logits, loss and parameter gradients;
CUDA trajectory equivalence was not established.

**These results explain a throughput trade-off, not equal model quality.**
Native vocabulary expansion adds 47 finite output classes; these variants
change architecture or the output distribution and cannot replace the trained
checkpoint directly. Individual effects need not add up, and gains depend on
shape, compiler and allocation. The released model retains RoPE, SwiGLU,
RMSNorm, bias-free linears and vocabulary 50,257.

[Individual trials](data/architecture/individual.csv),
[combined trials](data/architecture/combined.csv) and
[configurations, source fingerprints and limitations](data/architecture/methods.json)
provide the compact measurement record. Plotting is reproducible from these
exports; the final architecture GPU runners are included in the
[reproduction workflow](REPRODUCING.md).
A future training study could compare quality at equal tokens and equal time,
using individual ablations, combined configurations and repeated seeds.

### Faster HellaSwag evaluation

The original evaluator computed vocabulary logits for context and padding tokens
that never contributed to the ending likelihood. Projecting only the scored
hidden states avoids that work while preserving the full vocabulary and attention
context. Cross-example batching then reduces calls, but introduces padding;
sorting candidate windows by length makes that batching effective.

![HellaSwag throughput and allocated/reserved memory](assets/hellaswag-efficiency.png)

Three complete-file repetitions on one two-T4 allocation, final checkpoint,
FP32 eager scoring, 10,042 questions. Gains are medians of paired throughput
ratios against original evaluation; times are median maximum-rank durations.
All optimized variants project only scored positions. Memory is the worst
rank/repetition peak; reserved includes allocated.

| Evaluator | Seconds | Throughput gain | Allocated GiB | Reserved GiB |
| --- | ---: | ---: | ---: | ---: |
| Original, per question B4 | 177.8 | Reference | 0.602 | 1.818 |
| Scored positions, per question B4 | 146.9 | +21.0% | 0.571 | 1.279 |
| Cross-example B16 | 148.7 | +19.8% | 0.765 | 3.141 |
| Length-bucketed B16 | 121.1 | +47.0% | 0.813 | 8.168 |
| Length-bucketed B128 | 110.1 | +61.6% | 2.963 | 14.291 |

**What the comparisons establish:** projection alone improves throughput.
Unsorted pooling adds no benefit over per-question scored projection here.
At the same B16, bucketing improves throughput by **22.7%** over unsorted pooling.
B128 is faster again, with a much larger memory reserve. Its 61.6% throughput
gain means about **38.1% less elapsed time**, not 61.6% less time.

**Correctness:** all raw and normalized predictions match the original on every
run. Across 602,520 checked candidate likelihoods, the largest absolute difference
was **0.0001961**, below the fixed 0.001 tolerance.
Accuracy remains **30.15%** and
normalized accuracy **34.66%**. Window boundaries, tokenization and the character
normalization convention are unchanged; likelihoods are not bitwise identical.

**Inside training:** two disposable train/evaluate/train cycles per variant kept
optimizer and compiled-training state resident. All completed and returned to
training without OOM. Bucketed B16 HellaSwag took **118.0s** versus **174.7s** for
original evaluation, with peaks of **2.34 GiB allocated / 8.57 GiB reserved**.
B128 took **107.5s**, but reached **4.49 / 14.30 GiB** and triggered **10/8
allocation retries per rank** in both cycles. These retries are recovered CUDA
allocation failures followed by cache flushing; no OOM exception was thrown.
[PyTorch counter definitions](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.memory_stats.html).
B16 triggered no retries. Short random-weight integration cycles establish
transition/capacity behavior, not model quality or long-term training speed.

The supported evaluator now exposes scored-position projection and optional
length bucketing. The table measures the experimental implementation and its
integration adapter; the supported integration has CPU regression coverage but
has not been rebenchmarked on GPU. Keep per-question B4 as the default and choose
bucketed B16 explicitly as a practical speed/memory tradeoff. B128 is an explicit
higher-memory option. Exact allocator fragmentation and portability across
allocations remain unverified.

[Per-run measurements](data/hellaswag_efficiency/measurements.csv),
[standalone summary](data/hellaswag_efficiency/standalone_summary.csv),
[integration phases summarized by cycle](data/hellaswag_efficiency/integration_cycles.csv)
and [methods/source hashes](data/hellaswag_efficiency/methods.json) preserve the
measurement scope. See the [evaluation guide](GUIDE.md#evaluate-hellaswag)
for configuration.

### Avoiding unused work during generation

**Observation: disabling the KV cache did not make generation lighter.** With a
768-token prompt, the original uncached path peaked at **795 MiB allocated and
1,766 MiB reserved**, versus **794 MiB allocated and 846 MiB reserved** with
caching. The almost equal live-memory peaks, and higher uncached reservation,
prompted inspection of work beyond the attention cache.

![Allocated and reserved memory, grouped by prompt length with cache off/on](assets/generation-memory.png)

Dashed lines separate prompt lengths. Within each group, cache-off and cache-on
cases each show the original and updated implementation; colors distinguish
those implementations, not cache status.

**Investigation:** the original forward projected every supplied position into
50,257 vocabulary logits, although generation consumed only the final position.
A 768-position FP32 output occupies about **147 MiB**, versus **0.192 MiB** for
one position. The previous logits also remain referenced during the next
forward. Uncached decoding repeatedly creates overlapping large outputs as the
prefix grows; cached decoding normally creates one-position outputs after
prefill. These tensor sizes explain avoidable work, not an exact attribution
of whole-run peaks: the peak can move to other intermediate tensors.

**Change:** an explicit `last_token_only` option slices the final normalized
hidden state before the vocabulary projection. Generation enables it; earlier
states still supply attention context. Full-position scoring remains the
default for training and validation; HellaSwag now selects the scored positions.
Parameters and checkpoint format
are unchanged. At 768 prompt tokens, allocated peaks fall to **520 MiB uncached**
and **646 MiB cached**.

**Why cached generation can benefit too:** prefill still processes the entire
prompt. Originally it returned vocabulary predictions at every prompt position;
now it returns only the final prediction. Normal cached decode already had one
input position, so this change does not reduce its projection work:

| Cached phase | Original output positions | Updated output positions |
| --- | ---: | ---: |
| Prefill with T prompt tokens | T | 1 |
| Each ordinary decode step | 1 | 1 |
| Rebuild after the context limit | Up to 1,024 | 1 |

Timed cases stay within context, so their cached projection-work saving comes
from prefill, not boundary rebuilding. The separate prefill probes decrease,
but cached whole-generation throughput changes are small and variable. Their
repeat ranges cross zero at every tested prompt length; no consistent cached
speedup is established. In contrast, uncached throughput improves in all three
repetitions at each length, with median gains of **37% at 256 tokens** and
**41% at 768 tokens**. Gains below are throughput changes, not latency reductions.

**Verification:** identical final weights and input tokens, one T4, FP32, batch
one, no compilation/autocast. Each fresh process warms once and times three
32-token greedy continuations without EOS stopping; three repetitions compare
each implementation/cache/length configuration. Timing includes prefill and
decode, excluding loading, tokenization and initial prompt transfer.
All **37 jobs and 108 timed calls** completed. Logits passed fixed absolute and
relative tolerances of 1e-4; maximum absolute difference was 0.000032425.
Tested greedy and seeded sampled continuations matched at prompt lengths 32,
256, 768 and 1,020, including boundary rebuilding; timed pairs also matched.
These checks do not establish universal bitwise or cross-device equivalence.

Reserved includes reusable allocator blocks, not only live tensors; it must not
be added to allocated memory. No allocator trace was collected, so the reserved
reduction cannot be precisely attributed to removed logits. Memory peaks are
not an additive breakdown. No training-speed or model-quality gain is claimed.

**Results summary: compare the updated and original implementation within each
cache mode.** Memory savings are consistent in both modes; the reliable speed
benefit is in uncached generation.

![Throughput and allocated/reserved savings, uncached and cached](assets/generation-gains.png)

Each narrow throughput column is a repetition; black markers and labels show
median paired gains. Cached observations include regressions as well as gains.
Memory columns show identical peak savings across three repetitions; the two
memory metrics overlap and must not be summed.

[Per-process measurements](data/generation/measurements.csv),
[paired comparisons](data/generation/pairs.csv),
[summary](data/generation/summary.csv) and
[methods and provenance](data/generation/methods.json) retain the evidence.
The included plotting command regenerates both figures from these exports;
the final GPU runner is included in the [reproduction workflow](REPRODUCING.md).

## Correctness and reproduction

The 388-test CPU suite passed with Python 3.14.0 and PyTorch 2.14.0+cu126, with
CUDA initialization blocked. The declared minimum dependency versions have not
been tested as a compatibility matrix.

An additional 26 CPU staging checks cover local copies, ZIP/directory bootstrap,
input routing, capacity checks and interrupted replacement. These use small local
fixtures; they are not Kaggle transfer-speed measurements. See the
[staging workflow](REPRODUCING.md#stage-kaggle-inputs).

CPU tests cover the complete small local pipeline, checkpoint
corruption/identity, sampler progress, RNG restoration and cache boundaries. GPU
checks passed a tiny same-two-rank interrupted/resumed comparison with matching
next loss and weights. Final-model cache/logit checks passed at prompt lengths
8, 1,023 and 1,027. These bounded checks do not guarantee bitwise
reproducibility across hardware or world sizes.

The [reproduction guide](REPRODUCING.md) maps each final published study to its
notebook, required inputs, setup and expected reports. Nine notebooks cover
correctness, performance/scaling/profiling, GPU balance, individual/combined
architecture changes, generation samples/head projection, HellaSwag efficiency
and the independent model comparison. Intermediate exploratory studies remain
outside the release.

Execution and network setup are disabled by default. The comparison workflow
can explicitly download pinned external models, tokenizers, evaluation data and
the harness; other workflows use supplied local inputs. Preserve CUDA PyTorch,
use fresh outputs and retain incomplete runs. Packaged-layout CPU checks are
distinct from the original GPU measurements; see the guide's verification scope.

Regenerate figures on CPU with optional Matplotlib:

```sh
python -m pip install -e ".[plots]"

python scripts/plotting/plot_release_figures.py --output runs/figures
```

The output directory must be fresh. See the
[model card](MODEL_CARD.md#limitations) for training-provenance and model
limitations.
