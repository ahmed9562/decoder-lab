"""Native layer replacements; no padding, masked classes or frozen zero biases."""

import torch
from external_model import GPT, MLP, CausalSelfAttention  # pyright: ignore[reportMissingImports] -- optional reproduction setup
from external_model import GPTConfig as ExternalConfig  # pyright: ignore[reportMissingImports] -- optional reproduction setup
from torch import nn
from torch.nn import functional as F

from decoderlab.config import GPTConfig
from decoderlab.model import DecoderLab

VARIANTS = (
    "ours",
    "positions",
    "gelu",
    "layernorm",
    "biases",
    "vocabulary",
    "all",
    "external",
)


class LossOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, y):
        return self.model(x, y)[1]


class LearnedAttention(CausalSelfAttention):
    def forward(self, x, cos, sin, past_key_value=None, use_cache=False):
        return super().forward(x), None


class NativeModel(DecoderLab):
    def __init__(self, config, variant):
        super().__init__(config)
        self.learned_positions = variant in ("positions", "all")
        ec = ExternalConfig(
            config.block_size,
            config.vocab_size,
            config.n_layer,
            config.n_head,
            config.n_embd,
        )
        if self.learned_positions:
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
            nn.init.normal_(self.position_embedding.weight, std=0.02)
            del self.rope
            for block in self.blocks:
                block.att = LearnedAttention(ec)
                if variant != "all":
                    block.att.c_attn.register_parameter("bias", None)
                    block.att.c_proj.register_parameter("bias", None)
        if variant in ("gelu", "all"):
            for block in self.blocks:
                block.ffwd = MLP(ec)
                if variant != "all":
                    block.ffwd.c_fc.register_parameter("bias", None)
                    block.ffwd.c_proj.register_parameter("bias", None)
        if variant in ("layernorm", "all"):
            for block in self.blocks:
                block.norm1 = nn.LayerNorm(config.n_embd)
                block.norm2 = nn.LayerNorm(config.n_embd)
            self.ln_f = nn.LayerNorm(config.n_embd)
        if variant == "biases":
            for module in self.modules():
                if isinstance(module, nn.Linear) and module is not self.lm_head:
                    module.bias = nn.Parameter(torch.zeros(module.out_features))
        # Match the source initialization for ordinary replacement modules.
        # All endpoint uses external residual scaling, verified after weight mapping.
        self.apply(self._init_weights)
        if variant == "all":
            for name, module in self.named_modules():
                if isinstance(module, nn.Linear) and name.endswith(".c_proj"):
                    nn.init.normal_(
                        module.weight, std=0.02 * (2 * config.n_layer) ** -0.5
                    )

    def forward(self, idx, targets=None):
        if not self.learned_positions:
            return super().forward(idx, targets)
        _, length = idx.size()
        assert length <= self.block_size
        pos = torch.arange(0, length, dtype=torch.long, device=idx.device)
        pos_emb = self.position_embedding(pos)
        tok_emb = self.token_embedding(idx)
        x = tok_emb + pos_emb
        for block in self.blocks:
            x, _ = block(x, None, None)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = (
            None
            if targets is None
            else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        )
        return logits, loss


def external_name(name):
    """One-to-one all-endpoint parameter mapping; no tensor reshaping."""
    if name.startswith("token_embedding."):
        return name.replace("token_embedding.", "transformer.wte.")
    if name.startswith("position_embedding."):
        return name.replace("position_embedding.", "transformer.wpe.")
    if name.startswith("ln_f."):
        return "transformer." + name
    return (
        name.replace("blocks.", "transformer.h.")
        .replace(".norm1.", ".ln_1.")
        .replace(".norm2.", ".ln_2.")
        .replace(".att.", ".attn.")
        .replace(".ffwd.", ".mlp.")
    )


def make_model(
    implementation, *, vocab=None, length=1024, width=768, heads=12, layers=12
):
    if implementation not in VARIANTS:
        raise ValueError(implementation)
    size = vocab or (
        50304 if implementation in ("vocabulary", "all", "external") else 50257
    )
    config = GPTConfig(size, length, width, heads, layers, 0.0)
    if implementation == "external":
        model = GPT(ExternalConfig(length, size, layers, heads, width))
    elif implementation == "ours":
        model = DecoderLab(config)
    else:
        model = NativeModel(config, implementation)
    return LossOnly(model)
