# DecoderLab-124M model card

[Model files](https://huggingface.co/ahmed9562/decoder-lab123.6M) ·
[Source and workflows](https://github.com/ahmed9562/decoder-lab) ·
[Download and verification guide](ARTIFACTS.md)

## Model

Decoder Lab is a decoder-only next-token language model trained from scratch for
education and engineering exploration. It has 123,551,232 unique parameters: 12
pre-normalized Transformer layers, embedding width 768, 12 attention heads,
RMSNorm, SwiGLU, RoPE base 10,000 and tied token/output weights. Vocabulary size
is 50,257 and maximum context is 1,024 tokens. These properties were verified
against source and trusted local checkpoint tensors;
[Architecture](ARCHITECTURE.md) explains their implementation.

This is a pretrained base model, not an instruction-tuned assistant. It is
suitable for inspecting language-model mechanics, bounded generation/evaluation
experiments and studying a small training system. It is not validated for
high-stakes decisions, factual assistance, autonomous actions or production
deployment.

See the [recorded text-completion examples](data/generation/samples.csv) for
both readable prose and repetition, with full decoding settings. These selected
examples do not establish factual reliability.

## Data and tokenizer

The dataset manifests identify `HuggingFaceFW/fineweb-edu`, configuration
`sample-10BT`, source split train. Every 99th processed document was assigned
to validation. The corpus contains 9,574,404 train documents / 9,606,744,960
tokens and 97,697 validation documents / 97,941,427 tokens, stored in 97 train
and one validation uint16 shards. Manifest counts agree with recorded shard byte
counts. The reconstruction reference is revision
[`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/commit/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9).
A review of upstream history found no intervening commit between this
revision and the training run. This is an inferred reconstruction reference,
not a revision recorded during preparation; historical cache identity and
prepared-shard contents were not independently matched to it.

The tokenizer is BPE using Hugging Face Tokenizers, with seven reserved tokens
and saved vocabulary/merges/processing state. Its JSON supports exact reload and
inference. The original tokenizer-training corpus selection, limits and trainer
invocation are unavailable. This limits reproducibility of tokenizer training;
it does not require retraining to use the model. Do not substitute a same-size
vocabulary with different token IDs.

The original manifests are included in
[dataset_manifests](data/dataset_manifests/). They are v1 metadata without
tokenizer fingerprints or per-shard hashes. A tokenizer path is not
cryptographic proof of historical tokenizer/data mapping.

## Training

The final config uses context 1,024, microbatch 8 per rank, accumulation 4, two
GPUs, dropout 0, AdamW learning rate 0.0006, betas 0.9/0.95 and weight decay
0.1. Cosine scheduling warms up over 1 billion consumed tokens and reaches
minimum learning rate 0.00006. The target was 10 billion tokens; whole-step
granularity produced 10,000,007,168 consumed tokens. Training used two T4 GPUs
and continued across nine logged sessions.

Training consumed prepared token shards; preprocessing was a separate operation.
[Final run settings](../configs/final_run.yaml) retain hyperparameters with
portable path examples. Data preparation used
`--validation-every 99 --batch-size 4096`; manifest fields record no
document/token cap and 100-million target tokens/shard. The tokenizer-training
command is unavailable.

## Evaluation

| Measured historical result | Value |
| --- | ---: |
| Final validation cross-entropy | 3.088591 |
| Validation perplexity | 21.9461 |
| HellaSwag accuracy, 10,042 validation examples | 30.1534% |
| HellaSwag character-normalized accuracy | 34.6644% |

HellaSwag uses the documented project protocol: separately encoded
space-prefixed endings, ending-only log likelihood and sliding finite context. A
later unchanged-final evaluation reproduced both scores on all 10,042 examples.
All 40,168 choice likelihoods agreed with the pinned native-harness adapter
within absolute tolerance 0.001; every choice had identical tokenization and fit
context. This does not establish equivalence on overflowing or
boundary-divergent inputs, and the adapter is not HFLM. [Results](RESULTS.md)
  contains the protocol, measured exports and qualifications.

An [eight-model comparison](RESULTS.md#comparison-with-other-base-models) also
evaluates every checkpoint through pinned HFLM with its native tokenizer, FP32,
batch size one and a 1,024-token cap. DecoderLab scores 30.15% accuracy and 34.66%
normalized accuracy. Its normalized score is close to GPT-2 Muon and taby-mm;
the small differences do not establish superiority. Training data and budgets
differ, so this benchmark does not isolate architecture or training efficiency.

## Artifacts and inference

Generation requires the matching weights, configuration and tokenizer in one
directory:

```text
model/
  best.pt
  config.yaml
  tokenizer.json
```

```sh
decoderlab-generate --checkpoint model --prompt "The purpose of education is" --tokens 32 --device cpu
```

The original three-file inference bundle totals 498,330,237 bytes. The complete
original training bundle additionally contains `latest.pt` and `metrics.jsonl`,
totaling 1,981,135,338 bytes.
[SHA-256 inventory](data/final_run/artifact_inventory.csv) identifies the
originals. Load only trusted checkpoints. Model files are distributed separately
from source.

Distribution packages preserve weight/tokenizer bytes and use a portable
configuration. The training-state package also replaces local paths/session
identifiers and removes wall-clock timestamps from its metrics export. Original
artifacts remain separate evidence; the package's checksum manifest identifies
the distributed files. See the [artifact guide](ARTIFACTS.md).

The original bundle is legacy format. New v2 checkpoints require their immutable
`.artifacts` sidecars. Exact training resume additionally requires compatible
data, optimizer/scheduler/scaler state, settings and sampler/RNG topology. The
original checkpoint cannot retroactively supply missing rank-local RNG
snapshots.

## Limitations

- Outputs can be repetitive, inaccurate, biased or harmful. No safety/alignment
  evaluation, demographic fairness audit, memorization analysis or contamination
  audit was performed.
- Context is limited to 1,024 tokens; rolling generation does not retain
  unlimited history.
- The dataset revision is reconstructed from upstream history rather than
  recorded at preparation time; the tokenizer-training recipe remains
  unavailable. Document-based splitting does not establish deduplication or
  absence of train/validation leakage.
- The historical optimizer counter is 57 below the consumed-attempt/scheduler
  counter. A controlled induced-overflow test confirmed that AMP can skip a
  weight update while consumed-attempt counters advance. This is a plausible
  explanation for the discrepancy, but historical overflow events were not
  logged, so its cause remains unconfirmed.
- Tiny CPU tests and bounded two-rank GPU checks are not a guarantee across
  hardware, dependency versions or world-size changes. New-stage initialization
  and SFT are not implemented workflows.
- Throughput results come from five repetitions on a particular two-T4
  allocation. Scaling efficiency varies with the physical single-card baseline;
  a separate allocation showed a reversed faster-card index. Device operating
  conditions are a supported explanation, but their exact cause was not
  isolated. Total-memory savings and a meaningful prefetch speedup were not
  established. Nsight Compute counters were unavailable.

## License and attribution

Project code and released model weights are licensed under [MIT](../LICENSE).
Model packages include the same license. Upstream data and dependencies retain
their respective terms.

Data attribution:
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu),
[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag),
[Hugging Face Tokenizers](https://github.com/huggingface/tokenizers),
[PyTorch](https://pytorch.org/) and the
[LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) are
third-party projects/data used by this work. Their respective terms apply; this
repository's MIT license does not relicense upstream data or dependencies.
Benchmark data and training corpora are not bundled.
