# Architecture

Decoder Lab separates raw-text preprocessing, model execution and experiment
orchestration. Paths below are relative to `src/decoderlab/`. This page describes
source-verified implementation behavior; quantitative measurements are in
[Results](RESULTS.md).

## From text to tensors

Tokenizer training produces a reusable BPE JSON. Preparation loads it, splits
documents deterministically, appends EOS and writes compact token shards with
manifests. Model training only reads the prepared shards.

For tokens `[a, b, c, d, e]`, a context of four gives input `[a, b, c, d]` and
target `[b, c, d, e]`. Each position predicts its successor. Causal attention
cannot inspect a future target.

| Responsibility | Main source |
| --- | --- |
| BPE training and inference | `tokenizer/fast_bpe.py`, `tokenizer/training.py` |
| Document splitting and shards | `data/preparation/pipeline.py`, `data/preparation/shards.py` |
| Windows, sampling and CPU prefetch | `data/datasets.py`, `data/sampling.py`, `data/prefetch.py` |
| Model and generation cache | `model.py`, `generation/` |
| Training setup and resume | `training/initialization.py`, `training/resume.py`, `training/factory.py` |
| Accumulation, AMP and optimization | `training/step.py` |
| Validation and HellaSwag scoring | `evaluation/validation.py`, `evaluation/hellaswag.py` |
| Scheduling and training output | `training/loop.py`, `training/evaluation.py`, `training/logger.py` |
| Shared execution and measurements | `runtime/`, `observability/metrics.py` |
| Checkpoints and artifact identity | `checkpoints/`, `training/checkpoint.py`, `tokenizer/identity.py` |

CLI modules in `cli/` parse arguments and call reusable services or preparation
pipelines. Generation and evaluation services do not depend on training-session
construction. Training adapters coordinate these components through a shared
context; runtime helpers own device, distributed and precision handling.

The paths above are the implementation entry points. Installed command names
and the documented public API are unchanged.

## Transformer

```mermaid
flowchart TD
    I[Token IDs: batch × context] --> E[Token embedding]
    E --> N1[RMSNorm]
    N1 --> A[Causal attention: Q/K RoPE]
    A --> R1[Residual addition]
    E --> R1
    R1 --> N2[RMSNorm]
    N2 --> F[SwiGLU feed-forward]
    F --> R2[Residual addition]
    R1 --> R2
    R2 --> B[Repeat block: 12 layers total]
    B --> N3[Final RMSNorm]
    N3 --> H[Tied embedding/output projection]
    H --> L[Next-token logits and cross-entropy]
```

The final model uses embedding width 768, 12 attention heads and context 1,024.
Attention projects Q/K/V, applies rotary position embeddings to Q/K with base
10,000, and uses PyTorch scaled-dot-product attention. Each sublayer is
pre-normalized. The feed-forward transformation gates a value projection with
SiLU; residual connections carry information between sublayers. The output
projection shares the input embedding weights.

During generation, each layer can retain key/value tensors. A prompt is
processed in a prefill pass, then decoding advances one token at a time. Once
the context limit is exceeded, the generation path rebuilds a bounded context;
caching does not provide unlimited history.

Generation passes `last_token_only=True` to the forward method, projecting only
the final normalized hidden state to vocabulary logits. Earlier hidden states
still supply attention context. The default is `False`, preserving all-position
logits for ordinary forward calls; supplying targets with this
option enabled is rejected. Model parameters and checkpoint shapes are unchanged.

## Sampling and loading

**Epoch sampling** visits fixed-length sequences over the logical shard stream,
optionally shuffled. The final sequence is end-aligned and can overlap its
predecessor; batches wrap rather than discarding the tail. **Random sampling**
selects windows with replacement and does not guarantee complete coverage.

Shards are memory-mapped by default. Optional full preload uses compact arrays,
but RAM needs include both splits, processes and other runtime allocations. A
bounded CPU prefetch worker can instead prepare upcoming microbatches. The
producer may run ahead, while the public sampler advances only when a batch is
consumed. Checkpoints therefore resume from consumed progress; unread queue
entries are regenerated.

## Optimization and evaluation

Each attempted update clears gradients, accumulates normalized microbatch
losses, synchronizes DDP gradients on the final microbatch, unscales/clips
gradients and calls the optimizer through GradScaler where supported. Consumed
tokens per attempt are:

```text
context × microbatch per rank × accumulation steps × world size
```

The scheduler/token clock advances with consumed batches, including attempts
skipped by GradScaler. Separate applied/skipped counters record whether weights
changed. This distinction matters for interpreting the completed run's counters.
Whole attempts may overshoot a configured token target; YAML accepts literal
counts, not arithmetic expressions.

Loss evaluation uses independent deterministic dataset views rather than
consuming the training sampler. Progress PPL is based on current training loss;
validation PPL is `exp(validation loss)`. HellaSwag gathers ending-prediction
hidden states before vocabulary projection using `logits_positions=(rows, positions)`.
Optional cross-example pooling and length sorting preserve each question/choice
identity and score order. Generic scoring models without this selection interface
can fall back to full logits. HellaSwag scores candidate endings
separately and does not select the best checkpoint; validation loss does.

## Performance observation

The progress display exposes live loss/PPL, sampling coverage and evaluation
results. The performance subsystem also supplies synchronized throughput
windows, CPU/CUDA phase timers and JSONL performance records, including
evaluation and HellaSwag. Live throughput is an estimate; phase timers can nest
or overlap. Profiling can introduce synchronization, so measured observer
overhead is reported separately in
[Results](RESULTS.md#profiling-the-training-loop). External
Systems/PyTorch capture helpers live under `reproduction/performance/`, with
shared probes in `reproduction/shared/`, rather than in the model API.

## Checkpoint contract

`latest.pt` contains complete training state; `best.pt` supplies the model
selected by validation loss. New checkpoints collect torch/Python/NumPy/device
RNG state per rank. Exact RNG/sampler restoration requires the saved world size;
different-world-size migration is not supported as exact resume.

Writes use a same-directory temporary file and atomic replacement. New v2
checkpoint payloads bind immutable hashed `.artifacts` config/tokenizer files,
so mutable root convenience copies cannot silently substitute metadata. Keep
those referenced files when moving a v2 bundle. Legacy final-run bundles
continue to use root config/tokenizer sidecars; they do not retroactively gain
missing per-rank RNG or dataset identities.

Checkpoint loaders deserialize artifacts onto CPU. Generation, evaluation and
resume paths resolve their execution device separately, moving model weights
when needed; this keeps loading a checkpoint independent of the runtime device.

This is single-file atomic replacement with bound dependencies, not a multi-file
database transaction or a guarantee against every network filesystem/power-loss
failure. Read the [guide](GUIDE.md#resume-and-move-checkpoints) before moving or
resuming checkpoints.
