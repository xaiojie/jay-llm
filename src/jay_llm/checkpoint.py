"""Atomic, complete Jay-LLM training checkpoints."""

from __future__ import annotations

import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from jay_llm.config import ModelConfig, TrainingConfig
from jay_llm.schedule import WarmupCosineScheduler


@dataclass(slots=True)
class TrainState:
    """Progress stored only at completed optimizer-update boundaries."""

    step: int = 0
    tokens_seen: int = 0
    micro_batches_seen: int = 0
    last_loss: float | None = None

    def __post_init__(self) -> None:
        if self.step < 0 or self.tokens_seen < 0 or self.micro_batches_seen < 0:
            raise ValueError("training progress counters must be non-negative")


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        if not hasattr(torch.mps, "get_rng_state"):
            raise RuntimeError("this PyTorch build cannot capture MPS RNG state")
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["torch_cuda"]])
    if "torch_mps" in state:
        if not torch.backends.mps.is_available():
            raise RuntimeError("checkpoint contains MPS RNG state but MPS is unavailable")
        if not hasattr(torch.mps, "set_rng_state"):
            raise RuntimeError("this PyTorch build cannot restore MPS RNG state")
        torch.mps.set_rng_state(state["torch_mps"].cpu())


def _validate_tokenizer_sha256(value: str) -> None:
    if len(value) != 64:
        raise ValueError("tokenizer SHA-256 must contain 64 characters")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError("tokenizer SHA-256 must be hexadecimal") from error


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: WarmupCosineScheduler,
    state: TrainState,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
) -> Path:
    """Atomically save everything required for an exact trusted local resume."""

    _validate_tokenizer_sha256(tokenizer_sha256)
    if scheduler.current_step != state.step - 1:
        raise ValueError("scheduler progress must correspond to completed training steps")
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "train_state": asdict(state),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "tokenizer_sha256": tokenizer_sha256,
        "rng_state": _capture_rng_state(),
    }

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(payload, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return destination


def _validated_payload(
    payload: Any,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("checkpoint root must be a mapping")
    required = {
        "schema_version",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "train_state",
        "model_config",
        "training_config",
        "tokenizer_sha256",
        "rng_state",
    }
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"checkpoint is missing required keys: {sorted(missing)}")
    if payload["schema_version"] != 1:
        raise ValueError("checkpoint schema_version must be 1")
    if payload["model_config"] != asdict(model_config):
        raise ValueError("checkpoint model configuration does not match")
    if payload["training_config"] != asdict(training_config):
        raise ValueError("checkpoint training configuration does not match")
    if payload["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("checkpoint tokenizer SHA-256 does not match")
    scheduler_state = payload["scheduler_state"]
    train_state = payload["train_state"]
    if scheduler_state.get("current_step") != int(train_state.get("step", -1)) - 1:
        raise ValueError("checkpoint scheduler and train step are inconsistent")
    return payload


def _load_validated_payload(
    path: Path,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
    *,
    map_location: str | torch.device,
) -> dict[str, Any]:
    _validate_tokenizer_sha256(tokenizer_sha256)
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = torch.load(source, map_location=map_location, weights_only=False)
    return _validated_payload(payload, model_config, training_config, tokenizer_sha256)


def load_inference_checkpoint(
    path: Path,
    model: nn.Module,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
    *,
    map_location: str | torch.device = "cpu",
) -> TrainState:
    """Validate a trusted local checkpoint and restore model weights only."""

    payload = _load_validated_payload(
        path,
        model_config,
        training_config,
        tokenizer_sha256,
        map_location=map_location,
    )
    restored_state = TrainState(**payload["train_state"])
    model.load_state_dict(payload["model_state"], strict=True)
    return restored_state


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: WarmupCosineScheduler,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
    *,
    map_location: str | torch.device = "cpu",
) -> TrainState:
    """Strictly validate and restore a checkpoint created by this local project."""

    payload = _load_validated_payload(
        path,
        model_config,
        training_config,
        tokenizer_sha256,
        map_location=map_location,
    )

    restored_state = TrainState(**payload["train_state"])
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    _restore_rng_state(payload["rng_state"])
    return restored_state
