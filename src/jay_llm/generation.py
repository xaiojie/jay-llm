"""Autoregressive text-token generation for Jay-LLM."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn


def _validate_generation_inputs(
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    context_length: int,
    temperature: float,
    top_k: int | None,
) -> None:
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


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int | None,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if top_k is not None:
        kept = min(top_k, logits.shape[-1])
        top_values = torch.topk(logits, kept, dim=-1).values
        threshold = top_values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if temperature > 0:
        logits = logits / temperature
        logits = logits - logits.max(dim=-1, keepdim=True).values
        probabilities = torch.softmax(logits, dim=-1)
        return torch.multinomial(probabilities, num_samples=1, generator=generator)
    return torch.argmax(logits, dim=-1, keepdim=True)


def stream_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> Iterator[torch.Tensor]:
    """Yield generated token IDs using greedy decoding or temperature/top-k sampling."""

    _validate_generation_inputs(
        input_ids,
        max_new_tokens=max_new_tokens,
        context_length=context_length,
        temperature=temperature,
        top_k=top_k,
    )
    generated = input_ids.clone()
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                logits = model(generated[:, -context_length:])[:, -1, :]
                next_token = _sample_next_token(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                )
                generated = torch.cat((generated, next_token), dim=1)
                yield next_token
                if eos_id is not None and torch.all(next_token == eos_id).item():
                    return
    finally:
        model.train(was_training)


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
    """Generate and return input plus new token IDs."""

    generated = input_ids.clone()
    for next_token in stream_generate(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        context_length=context_length,
        temperature=temperature,
        top_k=top_k,
        eos_id=eos_id,
        generator=generator,
    ):
        generated = torch.cat((generated, next_token), dim=1)
    return generated
