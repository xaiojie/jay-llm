"""Native PyTorch decoder-only GPT modules for Jay-LLM."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional
from torch import nn

from jay_llm.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Explicit multi-head self-attention with a causal mask."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.query = nn.Linear(config.embedding_dim, config.embedding_dim, bias=config.qkv_bias)
        self.key = nn.Linear(config.embedding_dim, config.embedding_dim, bias=config.qkv_bias)
        self.value = nn.Linear(config.embedding_dim, config.embedding_dim, bias=config.qkv_bias)
        self.output = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        causal_mask = torch.triu(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, embedding_dim = tensor.shape
        return tensor.view(
            batch_size,
            sequence_length,
            self.num_heads,
            embedding_dim // self.num_heads,
        ).transpose(1, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, embedding_dim = inputs.shape
        queries = self._split_heads(self.query(inputs))
        keys = self._split_heads(self.key(inputs))
        values = self._split_heads(self.value(inputs))

        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        scores = scores.masked_fill(
            self.causal_mask[:sequence_length, :sequence_length],
            float("-inf"),
        )
        weights = functional.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)
        context = weights @ values
        context = context.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            embedding_dim,
        )
        return self.residual_dropout(self.output(context))


class FeedForward(nn.Module):
    """GPT feed-forward network with tanh-approximated GELU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.embedding_dim, config.ffn_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.ffn_hidden_dim, config.embedding_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class TransformerBlock(nn.Module):
    """Pre-norm attention and feed-forward residual block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs + self.attention(self.attention_norm(inputs))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class GPTModel(nn.Module):
    """Randomly initialized Jay-LLM decoder-only language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.output_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.apply(self._initialize_weights)
        if config.tie_input_output_embeddings:
            self.output_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        _, sequence_length = input_ids.shape
        if sequence_length == 0:
            raise ValueError("input sequence must not be empty")
        if sequence_length > self.config.context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context_length "
                f"{self.config.context_length}"
            )
        positions = torch.arange(sequence_length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_head(self.final_norm(hidden))


def language_model_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
) -> torch.Tensor:
    """Calculate next-token cross entropy while ignoring padding targets."""

    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError("logits and targets have incompatible language-model shapes")
    return functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
    )


def count_parameters(model: nn.Module) -> int:
    """Count unique trainable parameter elements."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
