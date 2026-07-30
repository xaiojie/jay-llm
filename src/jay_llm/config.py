"""Validated experiment configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture values required to construct a Jay-LLM model."""

    vocab_size: int
    context_length: int
    embedding_dim: int
    num_layers: int
    num_heads: int
    ffn_hidden_dim: int
    dropout: float
    qkv_bias: bool
    tie_input_output_embeddings: bool

    def __post_init__(self) -> None:
        positive_values = {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "embedding_dim": self.embedding_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ffn_hidden_dim": self.ffn_hidden_dim,
        }
        for name, value in positive_values.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.vocab_size > 65_535:
            raise ValueError("vocab_size must not exceed 65,535 for uint16 shards")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Bounded optimizer and runtime settings."""

    learning_rate: float
    min_lr_ratio: float
    warmup_ratio: float
    weight_decay: float
    betas: tuple[float, float]
    gradient_clip_norm: float
    micro_batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    max_runtime_minutes: float
    seed: int
    checkpoint_interval: int

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if len(self.betas) != 2 or any(not 0.0 <= beta < 1.0 for beta in self.betas):
            raise ValueError("betas must contain two values in [0, 1)")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        for name, value in {
            "micro_batch_size": self.micro_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_steps": self.max_steps,
            "checkpoint_interval": self.checkpoint_interval,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.max_runtime_minutes <= 30:
            raise ValueError("max_runtime_minutes must be greater than 0 and at most 30")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """All settings and artifact locations for one run."""

    model: ModelConfig
    training: TrainingConfig
    tokenizer_dir: Path
    train_manifest: Path
    output_dir: Path
    prompt: str

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], project_root: Path) -> ExperimentConfig:
        if raw.get("schema_version") != 1:
            raise ValueError("schema_version must be 1")
        model_raw = _mapping(raw, "model")
        training_raw = _mapping(raw, "training")
        paths_raw = _mapping(raw, "paths")
        betas_raw = training_raw.get("betas")
        if not isinstance(betas_raw, list) or len(betas_raw) != 2:
            raise ValueError("training.betas must be a two-item list")

        model = ModelConfig(**model_raw)
        training = TrainingConfig(
            learning_rate=float(training_raw["learning_rate"]),
            min_lr_ratio=float(training_raw["min_lr_ratio"]),
            warmup_ratio=float(training_raw["warmup_ratio"]),
            weight_decay=float(training_raw["weight_decay"]),
            betas=(float(betas_raw[0]), float(betas_raw[1])),
            gradient_clip_norm=float(training_raw["gradient_clip_norm"]),
            micro_batch_size=int(training_raw["micro_batch_size"]),
            gradient_accumulation_steps=int(training_raw["gradient_accumulation_steps"]),
            max_steps=int(training_raw["max_steps"]),
            max_runtime_minutes=float(training_raw["max_runtime_minutes"]),
            seed=int(training_raw["seed"]),
            checkpoint_interval=int(training_raw["checkpoint_interval"]),
        )
        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")

        return cls(
            model=model,
            training=training,
            tokenizer_dir=_resolve_path(project_root, paths_raw, "tokenizer_dir"),
            train_manifest=_resolve_path(project_root, paths_raw, "train_manifest"),
            output_dir=_resolve_path(project_root, paths_raw, "output_dir"),
            prompt=prompt,
        )


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _resolve_path(project_root: Path, paths: dict[str, Any], key: str) -> Path:
    value = paths.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"paths.{key} must be a non-empty string")
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load one YAML config and resolve artifact paths from its project root."""

    resolved_path = path.resolve()
    with resolved_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    config_dir = resolved_path.parent
    project_root = config_dir.parent if config_dir.name == "configs" else config_dir
    return ExperimentConfig.from_mapping(raw, project_root=project_root)
