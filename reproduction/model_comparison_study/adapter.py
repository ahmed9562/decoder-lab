"""Thin native model/tokenizer wrapping; HFLM owns all benchmark scoring."""

import json
from pathlib import Path


def native_tokenizer(path):
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast  # pyright: ignore[reportMissingImports] -- optional reproduction setup

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    backend = payload.get("tokenizer", payload)
    backend = Tokenizer.from_str(
        backend if isinstance(backend, str) else json.dumps(backend)
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
        unk_token="<unk>",
        model_max_length=1024,
        padding_side="right",
        name_or_path="decoderlab-local",
    )


def wrap_native(native, tokenizer):
    from transformers import PretrainedConfig, PreTrainedModel  # pyright: ignore[reportMissingImports] -- optional reproduction setup
    from transformers.modeling_outputs import CausalLMOutput  # pyright: ignore[reportMissingImports] -- optional reproduction setup

    class NativeWrapper(PreTrainedModel):
        config_class = PretrainedConfig
        base_model_prefix = "native"

        def __init__(self):
            super().__init__(
                PretrainedConfig(
                    vocab_size=native.token_embedding.num_embeddings,
                    max_position_embeddings=native.block_size,
                    is_encoder_decoder=False,
                    bos_token_id=None,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            )
            self.native = native

        def forward(self, input_ids, attention_mask=None, **kwargs):
            if attention_mask is not None and bool(
                (attention_mask[:, 1:] > attention_mask[:, :-1]).any()
            ):
                raise ValueError("Native adapter accepts right padding only")
            logits, _ = self.native(input_ids)
            return CausalLMOutput(logits=logits)

        def get_input_embeddings(self):
            return self.native.token_embedding

        def get_output_embeddings(self):
            return self.native.lm_head

    return NativeWrapper().eval()


def hflm(model, tokenizer, batch_size=4, max_length=1024):
    import torch
    from lm_eval.models.huggingface import HFLM  # pyright: ignore[reportMissingImports] -- optional reproduction setup

    return HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=batch_size,
        max_length=max_length,
        add_bos_token=False,
        logits_cache=False,
        softmax_dtype=torch.float32,
    )


def forward_reference(lm, context, ending):
    """Independent forward/log-softmax/gather check of the harness fixed-window policy."""
    import torch

    if not context or not ending or len(ending) > lm.max_length:
        raise ValueError(
            "Reference requires nonempty context/ending fitting max length"
        )
    tokens = (context + ending)[-(lm.max_length + 1) :]
    inputs = torch.tensor([tokens[:-1]], dtype=torch.long, device=lm.device)
    with torch.inference_mode():
        logits = lm.model(inputs).logits[0, -len(ending) :].float()
        targets = torch.tensor(ending, dtype=torch.long, device=lm.device)
        score = logits.log_softmax(-1).gather(1, targets[:, None]).sum().item()
        greedy = bool((logits.argmax(-1) == targets).all())
    return score, greedy


def score_pair(response):
    """Harness filtered multiple-choice response is one (likelihood, greedy) pair."""
    if len(response) != 2 or not isinstance(response[1], bool):
        raise ValueError("Unexpected pinned harness response schema")
    return float(response[0]), response[1]
