# Model artifacts

Model files are separate from the source repository and Python distributions.
Use the custom Decoder Lab implementation; these are PyTorch state-dict
checkpoints, not Transformers AutoModel files.

## Packages

Get model files from [the model repository](https://huggingface.co/ahmed9562/decoder-lab123.6M):

- [Inference bundle](https://huggingface.co/ahmed9562/decoder-lab123.6M/resolve/main/decoderlab-124m-inference.zip)
- [Training-state bundle](https://huggingface.co/ahmed9562/decoder-lab123.6M/resolve/main/decoderlab-124m-training-state.zip)
- [Model download checksums](https://huggingface.co/ahmed9562/decoder-lab123.6M/resolve/main/DOWNLOAD_SHA256SUMS.txt)

Source distributions, the wheel, reproduction bundle and source checksums are
available with [release v0.1.0](https://github.com/ahmed9562/decoder-lab/releases/tag/v0.1.0).
The [source repository](https://github.com/ahmed9562/decoder-lab) contains the
implementation and complete documentation.

| Package | Contents | Use |
| --- | --- | --- |
| `decoderlab-124m-inference.zip` | best.pt, config.yaml, tokenizer.json, model README, MIT license, provenance and checksums | Generation and standalone evaluation |
| `decoderlab-124m-training-state.zip` | Inference contents plus latest.pt, sanitized metrics and resume notes | Continue training with compatible prepared data |

Both archives extract into `decoderlab-124m/`. The inference weights and tokenizer
retain their original bytes. Training-state optimizer/scheduler/scaler/sampler
bytes are also preserved. Configuration paths are portable; locate data through
explicit overrides. The metrics export preserves numerical records and session
order while removing wall-clock timestamps and original session/path identifiers.
It is not the raw historical file. `ARTIFACTS.json` records transformations and
original artifact hashes; `SHA256SUMS.txt` identifies distributed file bytes.

The packages contain no training shards, benchmark datasets or external models.
Prebuilt shards are optional: source data can instead be prepared with the
[documented workflow](GUIDE.md#run-a-complete-local-workflow).

## Verify and load

Verify a downloaded archive against its published SHA-256 before extraction.
For example, on Linux or Kaggle:

```sh
sha256sum decoderlab-124m-inference.zip
unzip decoderlab-124m-inference.zip
cd decoderlab-124m
sha256sum -c SHA256SUMS.txt
```

On Windows, `Get-FileHash -Algorithm SHA256 <file>` computes the corresponding
SHA-256. Compare it with the distributed checksum list. Load only trusted model
checkpoints. Install the project and its appropriate CPU/CUDA Torch build first;
see [installation](GUIDE.md#choose-a-compute-backend).

From the directory containing the extracted `decoderlab-124m` folder:

```sh
decoderlab-generate --checkpoint decoderlab-124m --device cpu --prompt "The purpose of education is" --tokens 32
```

GPU generation can use `--device cuda`. HellaSwag-only evaluation requires a
separately obtained labeled JSONL, but no prepared training shards:

```sh
decoderlab-evaluate --checkpoint decoderlab-124m --device cuda --hellaswag-only --hellaswag-path data/hellaswag/hellaswag_val.jsonl --hellaswag-max-examples 0
```

Loss evaluation needs compatible prepared train/validation shards and an explicit
`--tokens-path` if they are not at the portable configuration's location.
Use `--no-hellaswag` for loss-only evaluation without the benchmark JSONL.
Resume additionally needs `latest.pt`; configure `resume.checkpoint_dir`, relocated
`data.shards_dir` and a total target above the already consumed token count.
The saved run enabled HellaSwag: provide its local file or set
`evaluation.hellaswag.enabled: false` in the resume configuration.
Historical rank-specific RNG limitations and the optimizer-counter discrepancy
remain disclosed in the [model card](MODEL_CARD.md#limitations).

## License and attribution

Released model weights and project-authored package files use [MIT](../LICENSE).
Each package contains LICENSE. Dataset/dependency attribution is in the model
README and [model card](MODEL_CARD.md#license-and-attribution); their respective
terms remain applicable. The release includes neither training corpora nor
HellaSwag data.
