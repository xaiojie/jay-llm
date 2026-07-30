"""Strict local inference runtime construction for Jay-LLM checkpoints."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from jay_llm.checkpoint import TrainState, load_inference_checkpoint
from jay_llm.config import ExperimentConfig, load_experiment_config
from jay_llm.device import select_device
from jay_llm.model import GPTModel
from jay_llm.tokenizer import SPECIAL_TOKEN_IDS, load_tokenizer


@dataclass(frozen=True, slots=True)
class PreparedPrompt:
    """Tokenized prompt plus context-window truncation metadata."""

    input_ids: torch.Tensor
    original_token_count: int
    truncated: bool


@dataclass(slots=True)
class InferenceRuntime:
    """Validated artifacts required for local Jay-LLM inference."""

    config: ExperimentConfig
    tokenizer: Tokenizer
    model: GPTModel
    device: torch.device
    state: TrainState

    def prepare_prompt(self, text: str) -> PreparedPrompt:
        """Encode one stateless prompt and left-truncate it to the model context."""

        token_ids = []
        if text.strip():
            token_ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        original_token_count = len(token_ids)
        if not token_ids:
            token_ids = [SPECIAL_TOKEN_IDS["<|bos|>"]]
        truncated = len(token_ids) > self.config.model.context_length
        token_ids = token_ids[-self.config.model.context_length :]
        return PreparedPrompt(
            input_ids=torch.tensor([token_ids], dtype=torch.long, device=self.device),
            original_token_count=original_token_count,
            truncated=truncated,
        )


def load_inference_runtime(
    config_path: Path,
    checkpoint_path: Path,
    *,
    requested_device: str = "auto",
) -> InferenceRuntime:
    """Load and strictly validate one trusted local inference runtime."""

    config = load_experiment_config(config_path)
    device = select_device(requested_device)
    tokenizer_path = config.tokenizer_dir / "tokenizer.json"
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.model.vocab_size:
        raise ValueError("config vocab_size does not match tokenizer")

    model = GPTModel(config.model).to(device)
    state = load_inference_checkpoint(
        checkpoint_path,
        model,
        config.model,
        config.training,
        tokenizer_sha256,
        map_location=device,
    )
    return InferenceRuntime(
        config=config,
        tokenizer=tokenizer,
        model=model,
        device=device,
        state=state,
    )
