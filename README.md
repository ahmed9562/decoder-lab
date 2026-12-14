# Decoder Lab

[Source](https://github.com/ahmed9562/decoder-lab) ·
[Model weights](https://huggingface.co/ahmed9562/decoder-lab123.6M) ·
[Release downloads](https://github.com/ahmed9562/decoder-lab/releases/tag/v0.1.0)

**A language model built from scratch as an educational project, grown into an
engineering portfolio project.**

Decoder Lab is a small, inspectable language-model training system. It covers
the path from BPE tokenization and document preparation through Transformer
training, checkpointing, evaluation, resuming, and text generation.

## Why I built it

I began with a deliberately simple LLM implementation to learn how the pieces
work by building them from scratch. The project grew as I explored the
engineering around that model: reliable checkpoints and resume, data identity,
evaluation, performance measurement, and reproducible experiments. The
educational goal is still central; the added engineering work makes it a
broader portfolio project, not a claim that this small model is production-ready
or competitive with current foundation models.

## The model and the run

| Property | Value |
| --- | --- |
| Parameters | 123,551,232; tied embeddings/output projection |
| Architecture | 12 layers, width 768, 12 attention heads |
| Context / vocabulary | 1,024 tokens / 50,257 tokens |
| Training data | FineWeb-Edu `sample-10BT` |
| Consumed training tokens | 10,000,007,168 |
| Final validation loss / perplexity | 3.0886 / 21.95 |
| HellaSwag accuracy / normalized | 30.15% / 34.66%, 10,042 examples |

Results use a documented evaluation protocol; see [Results](docs/RESULTS.md) and
the [model card](docs/MODEL_CARD.md) for measurements, provenance, and
limitations. The scores are not a general measure of language ability.

![Training and HellaSwag measurements](docs/assets/training-results.png)

## Try it

Start with the [5-minute quickstart](docs/QUICKSTART.md) for a CPU-only demo
using a tiny synthetic dataset. It demonstrates the pipeline, not the released
model's quality. For configuration and complete workflows, see the
[user guide](docs/GUIDE.md).

Model weights are distributed separately from the source. The
[artifact guide](docs/ARTIFACTS.md) describes the inference and training-state
packages and how to verify and load a bundle.

## An optional test-quality experiment

Mutation testing is not part of the original model-building goal. While using
AI coding agents on additional work, I started asking how to evaluate generated
code when people cannot review it as quickly as it can be produced—and when
tests may also be AI-generated. Ordinary passing tests alone do not answer
whether the tests would notice a relevant code change.

Mutation testing offers a narrower experiment: make small controlled changes
to code and check whether selected tests detect them. I added it as an optional
way to probe test strength and practice agentic coding. It does **not** prove
code correctness or establish that AI-generated code or tests are trustworthy.

A same-code comparison after strengthening tests showed more mutants detected
and fewer survivors and unassociated mutants. This is useful evidence about
changes in test response, not a protocolized study of mutation testing's
effectiveness for AI-assisted code review or proof that generated code and tests
are trustworthy. A later staged CPU/GPU campaign followed further test
strengthening and the Pydantic configuration revision. It is a cumulative
result, not an extension of the same-code test-only comparison. Other workflows
I experimented with are not part of this project. See the
[developer guide](docs/DEVELOPMENT.md) for both results and the
[mutation-testing guide](docs/MUTATION_TESTING.md) for the workflow and scope.

## Project guides

- [Quickstart](docs/QUICKSTART.md) — create an environment and run the local demo.
- [User guide](docs/GUIDE.md) — configure and run the model workflows.
- [Developer and testing guide](docs/DEVELOPMENT.md) — use the terminal task menu,
  run tests, and build packages.
- [Architecture](docs/ARCHITECTURE.md) — source-level design and responsibilities.
- [Reproducing the results](docs/REPRODUCING.md) — rerun the published studies.
- [Artifacts](docs/ARTIFACTS.md) — verify and load distributed model files.

The terminal developer menu works in VS Code's integrated terminal or a
terminal in another IDE; see the [developer guide](docs/DEVELOPMENT.md).

## Scope and limitations

This is a base language model for educational and bounded engineering
experiments, not an instruction-following assistant. It can repeat text and
produce inaccurate or biased outputs. No safety/alignment, fairness,
memorization, or contamination audit was performed. Training provenance and
reproducibility limits are described in the [model card](docs/MODEL_CARD.md).

The project code and released weights use the MIT license. Upstream data and
dependencies retain their own terms; see the [model card](docs/MODEL_CARD.md#license-and-attribution).
