"""Transformer language model components used by DecoderLab."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import GPTConfig
from .generation import (
    FrequencyPenaltyProcessor,
    GenerationConfig,
    GreedySampler,
    MinPWarper,
    MultinomialSampler,
    PresencePenaltyProcessor,
    RepetitionPenaltyProcessor,
    TemperatureWarper,
    TopKWarper,
    TopPWarper,
    sample_next_token,
)
from .generation.warpers import LogitsWarper


class RoPE(nn.Module):
    def __init__(self, head_dim, block_size, base=10000):
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension.")

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

        positions = torch.arange(block_size, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        # Precompute the tables in FP32.
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, T):
        return self.cos[:T], self.sin[:T]

    @staticmethod
    def apply_rotary(x, cos, sin):
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        out = torch.empty_like(x)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos

        return out


class CausalSelfAttention(nn.Module):
    """Multi-head attention using SDPA causality, RoPE and an optional KV cache."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.out_projection = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout_p = config.dropout
        # TO DELETE is redundant—a leftover from the pre-SDPA implementation. (att_dropout)
        self.att_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        )
        self.resid_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:

        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=-1)

        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        # Apply RoPE to the newly computed Q and K.
        q = RoPE.apply_rotary(q, cos, sin)
        k = RoPE.apply_rotary(k, cos, sin)

        # Append the new K/V to the previous cache.
        if past_key_value is not None:
            if T != 1:
                raise ValueError(
                    "Cached decoding currently supports one new token per call."
                )

            past_k, past_v = past_key_value

            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)

        present_key_value = (k, v) if use_cache else None

        # If there is a cache, all keys are historical or current.
        # No causal mask is needed for single-token decoding.
        is_causal = past_key_value is None

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=(self.attn_dropout_p if self.training else 0.0),
            is_causal=is_causal,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.out_projection(y)

        return self.resid_dropout(y), present_key_value


class FeedForward(nn.Module):
    """Position-wise feed-forward network used inside a Transformer block."""

    def __init__(self, config: GPTConfig):
        super().__init__()

        hidden_dim = int(8 * config.n_embd / 3)
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.gate_value = nn.Linear(
            config.n_embd,
            2 * hidden_dim,
            bias=False,
        )
        self.out = nn.Linear(hidden_dim, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        x = F.silu(gate) * value
        x = self.out(x)

        return self.dropout(x)


class Block(nn.Module):
    """Pre-norm Transformer block with attention and feed-forward sublayers."""

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.norm1 = nn.RMSNorm(config.n_embd)
        self.att = CausalSelfAttention(config)
        self.norm2 = nn.RMSNorm(config.n_embd)
        self.ffwd = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_key_value=None,
        use_cache: bool = False,
    ):

        residual = x
        x = self.norm1(x)

        attn_output, present_key_value = self.att(
            x,
            cos,
            sin,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )

        x = residual + attn_output

        residual = x
        x = self.norm2(x)
        x = residual + self.ffwd(x)

        return x, present_key_value


class DecoderLab(nn.Module):
    """Small decoder-only Transformer language model."""

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.config = config
        self.block_size = config.block_size
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.rope = RoPE(
            head_dim=config.n_embd // config.n_head, block_size=self.block_size
        )
        self.blocks = nn.ModuleList([Block(self.config) for _ in range(config.n_layer)])
        self.ln_f = nn.RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.drop = nn.Dropout(config.dropout)
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def device(self) -> torch.device:
        """The device the model's parameters currently live on.

        This is here so generate() (and anything else) never needs a module-level
        `device` variable — it can always ask the model directly, and the answer
        stays correct after .to(device) no matter which script or process calls in.
        """
        return next(self.parameters()).device

    def num_parameters(self, trainable_only: bool = True) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if (p.requires_grad or not trainable_only)
        )

    supports_logits_positions = True

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_logits: bool = True,
        past_key_values=None,
        use_cache: bool = False,
        last_token_only: bool = False,
        logits_positions: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Return full logits, the final position, or indexed scoring positions.

        logits_positions=(rows, positions) gathers normalized hidden states before
        the head and returns (N, vocab) logits. Both indices are matching 1D long
        tensors on the input device. Selection excludes targets and KV caching;
        ordinary training and generation retain their existing behavior.
        """
        _, T = idx.shape

        if logits_positions is not None:
            if (
                targets is not None
                or last_token_only
                or use_cache
                or past_key_values is not None
            ):
                raise ValueError(
                    "logits_positions requires uncached scoring without targets or last_token_only."
                )
            rows, positions = logits_positions
            if (
                rows.ndim != 1
                or positions.ndim != 1
                or rows.shape != positions.shape
                or rows.dtype != torch.long
                or positions.dtype != torch.long
                or rows.device != idx.device
                or positions.device != idx.device
            ):
                raise ValueError(
                    "logits_positions requires matching 1D long index tensors on the input device."
                )

        if last_token_only and targets is not None:
            raise ValueError("last_token_only cannot be used with training targets.")

        if use_cache and self.training:
            raise RuntimeError("KV caching is intended for evaluation/inference.")

        if use_cache and targets is not None:
            raise ValueError(
                "Targets cannot be provided when using the inference cache."
            )

        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True.")

        if past_key_values is not None:
            if len(past_key_values) != len(self.blocks):
                raise ValueError("Incorrect number of layer caches.")

            past_length = past_key_values[0][0].size(-2)

            if any(past_k.size(-2) != past_length for past_k, _ in past_key_values):
                raise ValueError("Inconsistent cache lengths.")
        else:
            past_length = 0

        if past_length + T > self.block_size:
            raise ValueError("KV cache exceeds block_size. Reset or crop the cache.")

        tok_emb = self.token_embedding(idx)
        x = self.drop(tok_emb)

        # RoPE positions must continue from the previous cache length.
        cos, sin = (
            self.rope.cos[past_length : past_length + T],
            self.rope.sin[past_length : past_length + T],
        )

        cos = cos.to(device=x.device, dtype=x.dtype)
        sin = sin.to(device=x.device, dtype=x.dtype)

        presents: list[tuple[torch.Tensor, torch.Tensor]] = []

        for i, block in enumerate(self.blocks):
            past = past_key_values[i] if past_key_values is not None else None

            x, present = block(
                x,
                cos,
                sin,
                past_key_value=past,
                use_cache=use_cache,
            )

            if use_cache:
                assert present is not None
                presents.append(present)

        x = self.ln_f(x)
        # Select hidden states before the expensive vocabulary projection.
        if last_token_only:
            x = x[:, -1:, :]
        elif logits_positions is not None:
            x = x[logits_positions[0], logits_positions[1]]
        logits = self.lm_head(x)

        if use_cache:
            return logits, None, tuple(presents)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        if not return_logits:
            return None, loss

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        config: GenerationConfig | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:

        if idx.ndim != 2 or idx.size(1) == 0:
            raise ValueError("idx must have shape (B, T), with T > 0")

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")

        if max_new_tokens == 0:
            return idx

        if config is None:
            config = GenerationConfig()

        # Build processors
        processors = []

        if config.repetition_penalty != 1.0:
            processors.append(
                RepetitionPenaltyProcessor(
                    penalty=config.repetition_penalty,
                    window=config.repetition_window,
                )
            )

        if config.frequency_penalty != 0:
            processors.append(
                FrequencyPenaltyProcessor(penalty=config.frequency_penalty)
            )

        if config.presence_penalty != 0:
            processors.append(PresencePenaltyProcessor(penalty=config.presence_penalty))

        # Build warpers
        warpers: list[LogitsWarper] = [
            TemperatureWarper(config.temperature),
        ]

        if config.top_k is not None:
            warpers.append(TopKWarper(config.top_k))

        if config.top_p is not None:
            warpers.append(TopPWarper(config.top_p))

        if config.min_p is not None:
            warpers.append(MinPWarper(config.min_p))

        # Select sampler
        sampler = MultinomialSampler() if config.sampling else GreedySampler()

        was_training = self.training
        self.eval()

        finished = torch.zeros(
            idx.size(0),
            dtype=torch.bool,
            device=idx.device,
        )

        try:
            # Initial KV-cache prefill
            if use_cache:
                context = idx[:, -self.block_size :]

                logits, _, past_key_values = self(
                    context,
                    use_cache=True,
                    last_token_only=True,
                )

                cache_length = context.size(1)

            for step in range(max_new_tokens):
                if use_cache:
                    last_logits = logits[:, -1, :]

                else:
                    context = idx[:, -self.block_size :]

                    logits, _ = self(context, last_token_only=True)

                    last_logits = logits[:, -1, :]

                # Apply modular generation pipeline
                sample = sample_next_token(
                    logits=last_logits,
                    input_ids=idx,
                    processors=processors,
                    warpers=warpers,
                    sampler=sampler,
                )

                # Preserve finished sequences
                if eos_token_id is not None:
                    sample = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(sample, eos_token_id),
                        sample,
                    )

                idx = torch.cat((idx, sample), dim=1)

                if eos_token_id is not None:
                    finished |= sample.squeeze(1).eq(eos_token_id)

                    if finished.all():
                        break

                if step == max_new_tokens - 1:
                    break

                if use_cache:
                    if cache_length < self.block_size:
                        logits, _, past_key_values = self(
                            sample,
                            past_key_values=past_key_values,
                            use_cache=True,
                            last_token_only=True,
                        )

                        cache_length += 1

                    else:
                        context = idx[:, -self.block_size :]

                        logits, _, past_key_values = self(
                            context,
                            use_cache=True,
                            last_token_only=True,
                        )

                        cache_length = context.size(1)

        finally:
            if was_training:
                self.train()

        return idx
