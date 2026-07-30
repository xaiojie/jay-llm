"""Autoregressive text-token generation for Jay-LLM."""

from __future__ import annotations

import torch
from torch import nn


def generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate token IDs using greedy decoding or temperature/top-k sampling."""

    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have non-empty shape [batch, time]")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    generated = input_ids.clone()
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                logits = model(generated[:, -context_length:])[:, -1, :]
                if top_k is not None:
                    kept = min(top_k, logits.shape[-1])
                    top_values = torch.topk(logits, kept, dim=-1).values
                    threshold = top_values[:, -1].unsqueeze(-1)
                    logits = logits.masked_fill(logits < threshold, float("-inf"))
                if temperature > 0:
                    logits = logits / temperature
                    logits = logits - logits.max(dim=-1, keepdim=True).values
                    probabilities = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(
                        probabilities,
                        num_samples=1,
                        generator=generator,
                    )
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                generated = torch.cat((generated, next_token), dim=1)
                if eos_id is not None and torch.all(next_token == eos_id).item():
                    break
    finally:
        model.train(was_training)
    return generated
