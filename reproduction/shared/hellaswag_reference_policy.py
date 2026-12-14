"""Diagnostic mirror of documented harness policies, NOT harness parity evidence.

Historical project scoring remains unchanged. Pin/compare the actual harness
separately before claiming equivalence. This module never downloads data.
"""

import torch
import torch.nn.functional as F


def encode_pair(tokenizer, context, continuation):
    trailing = len(context) - len(context.rstrip())
    if trailing:
        continuation = context[-trailing:] + continuation
        context = context[:-trailing]
    prefix = tokenizer.encode(context)
    whole = tokenizer.encode(context + continuation)
    return tuple(prefix), tuple(whole[len(prefix) :])


@torch.inference_mode()
def score_fixed_window(model, context, ending, block_size, device):
    if not context or not ending or len(ending) > block_size:
        raise ValueError(
            "Fixed-window reference policy requires nonempty context/ending and ending <= context limit"
        )
    combined = (tuple(context) + tuple(ending))[-(block_size + 1) :]
    inputs = torch.tensor([combined[:-1]], dtype=torch.long, device=device)
    logits, _ = model(inputs)
    selected = logits[0, -len(ending) :].float()
    targets = torch.tensor(ending, dtype=torch.long, device=device)
    return -F.cross_entropy(selected, targets, reduction="sum").item()
