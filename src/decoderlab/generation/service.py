"Generation service."

from __future__ import annotations

import torch

from decoderlab.checkpoints.loading import load_best_model
from decoderlab.generation import GenerationConfig
from decoderlab.model import DecoderLab
from decoderlab.runtime.device import resolve_device
from decoderlab.runtime.precision import get_amp_dtype


def generate(
    checkpoint_dir: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    repetition_penalty: float = 1.0,
    repetition_window: int | None = None,
    device: str = "auto",
    eos_token_id: int | None = None,
    use_cache: bool = True,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    sampling: bool = True,
    precision: str = "fp32",
) -> str:

    if not prompt:
        raise ValueError("prompt must not be empty")

    gpt_config, _, tokenizer, best_state = load_best_model(
        checkpoint_dir,
        device,
    )

    resolved_device = resolve_device(device)

    amp_dtype = get_amp_dtype(resolved_device, precision=precision)
    model = DecoderLab(gpt_config).to(resolved_device)

    model.load_state_dict(best_state["model"])
    model.eval()

    print(
        f"Loaded checkpoint from step "
        f"{best_state['step']} "
        f"({model.num_parameters():,} params)"
    )

    idx = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=model.device,
    )

    generation_config = GenerationConfig(
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        sampling=sampling,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
    )

    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=resolved_device.split(":")[0],
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ),
    ):
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            config=generation_config,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
        )

    return tokenizer.decode(out[0].tolist())
