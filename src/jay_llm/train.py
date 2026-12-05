"""Deterministic bounded training for Jay-LLM smoke and pilot runs."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import Dataset

from jay_llm.checkpoint import TrainState, load_checkpoint, save_checkpoint
from jay_llm.config import ModelConfig, TrainingConfig
from jay_llm.model import language_model_loss
from jay_llm.schedule import WarmupCosineScheduler


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Measured outcome of one bounded training invocation."""

    state: TrainState
    initial_loss: float
    final_loss: float
    elapsed_seconds: float
    metrics_path: Path
    latest_checkpoint: Path
    stopped_early: bool = False
    stop_reason: str | None = None


def seed_everything(seed: int) -> None:
    """Seed Python and all currently available PyTorch devices."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available() and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


def _batch_at(
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    *,
    micro_batch_size: int,
    micro_batch_index: int,
    overfit_single_batch: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dataset_length = len(dataset)
    if dataset_length <= 0:
        raise ValueError("training dataset must not be empty")
    start = 0 if overfit_single_batch else (micro_batch_index * micro_batch_size) % dataset_length
    examples = [dataset[(start + offset) % dataset_length] for offset in range(micro_batch_size)]
    inputs = torch.stack([example[0] for example in examples])
    targets = torch.stack([example[1] for example in examples])
    if inputs.shape != targets.shape:
        raise ValueError("training inputs and targets must have identical shapes")
    return inputs, targets


def build_optimizer_and_scheduler(
    model: nn.Module,
    training_config: TrainingConfig,
) -> tuple[AdamW, WarmupCosineScheduler]:
    """Build the exact optimizer and scheduler required by checkpoints."""

    optimizer = AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        betas=training_config.betas,
        weight_decay=training_config.weight_decay,
    )
    if training_config.warmup_ratio == 0 or training_config.max_steps == 1:
        warmup_steps = 0
    else:
        warmup_steps = max(1, int(training_config.max_steps * training_config.warmup_ratio))
        warmup_steps = min(warmup_steps, training_config.max_steps - 1)
    scheduler = WarmupCosineScheduler(
        optimizer,
        total_steps=training_config.max_steps,
        warmup_steps=warmup_steps,
        peak_lr=training_config.learning_rate,
        min_lr=training_config.learning_rate * training_config.min_lr_ratio,
    )
    return optimizer, scheduler


def _loss_for_batch(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    inputs = inputs.to(device)
    targets = targets.to(device)
    return language_model_loss(model(inputs), targets, ignore_index=0)


def evaluate_loss(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    *,
    micro_batch_size: int,
    micro_batch_index: int,
    device: torch.device,
    overfit_single_batch: bool = False,
    num_batches: int = 1,
) -> float:
    """Evaluate one or more deterministic batches without consuming training RNG."""

    if num_batches <= 0:
        raise ValueError("num_batches must be positive")
    losses: list[float] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for offset in range(num_batches):
                inputs, targets = _batch_at(
                    dataset,
                    micro_batch_size=micro_batch_size,
                    micro_batch_index=micro_batch_index + offset,
                    overfit_single_batch=overfit_single_batch,
                )
                losses.append(_loss_for_batch(model, inputs, targets, device).item())
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


def _gradients_are_finite(model: nn.Module) -> bool:
    return all(
        torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def _perplexity(loss: float) -> float:
    return math.exp(min(loss, 20.0))


def train_steps(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
    output_dir: Path,
    *,
    device: torch.device,
    target_steps: int | None = None,
    resume_path: Path | None = None,
    overfit_single_batch: bool = False,
    validation_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]] | None = None,
    validation_batches: int = 1,
) -> TrainingResult:
    """Train up to a total target step with exact save/resume semantics."""

    target = training_config.max_steps if target_steps is None else target_steps
    if not 0 < target <= training_config.max_steps:
        raise ValueError("target_steps must be in [1, training_config.max_steps]")
    if validation_batches <= 0:
        raise ValueError("validation_batches must be positive")
    destination = Path(output_dir).resolve()
    checkpoint_dir = destination / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = destination / "metrics.jsonl"

    model.to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, training_config)

    if resume_path is None:
        if metrics_path.exists():
            raise FileExistsError(f"fresh run would overwrite existing metrics: {metrics_path}")
        seed_everything(training_config.seed)
        state = TrainState()
        metrics_mode = "x"
    else:
        if not metrics_path.is_file():
            raise FileNotFoundError(f"resume metrics file is missing: {metrics_path}")
        state = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            model_config,
            training_config,
            tokenizer_sha256,
            map_location=device,
        )
        metrics_mode = "a"
    if state.step >= target:
        raise ValueError(f"checkpoint step {state.step} already reached target {target}")

    initial_loss = evaluate_loss(
        model,
        dataset,
        micro_batch_size=training_config.micro_batch_size,
        micro_batch_index=state.micro_batches_seen,
        device=device,
        overfit_single_batch=overfit_single_batch,
    )
    invocation_start = time.monotonic()
    invocation_start_tokens = state.tokens_seen
    latest_checkpoint = Path(resume_path).resolve() if resume_path is not None else checkpoint_dir
    stopped_early = False
    stop_reason: str | None = None

    with metrics_path.open(metrics_mode, encoding="utf-8") as metrics_file:
        while state.step < target:
            if time.monotonic() - invocation_start >= training_config.max_runtime_minutes * 60:
                latest_checkpoint = save_checkpoint(
                    checkpoint_dir / f"step-{state.step:06d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    state,
                    model_config,
                    training_config,
                    tokenizer_sha256,
                )
                stopped_early = True
                stop_reason = "max_runtime_minutes"
                break

            learning_rate = scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0
            for _ in range(training_config.gradient_accumulation_steps):
                inputs, targets = _batch_at(
                    dataset,
                    micro_batch_size=training_config.micro_batch_size,
                    micro_batch_index=state.micro_batches_seen,
                    overfit_single_batch=overfit_single_batch,
                )
                loss = _loss_for_batch(model, inputs, targets, device)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("training loss is NaN or Inf")
                (loss / training_config.gradient_accumulation_steps).backward()
                accumulated_loss += loss.item()
                state.micro_batches_seen += 1
                state.tokens_seen += inputs.numel()

            if not _gradients_are_finite(model):
                raise FloatingPointError("training gradients contain NaN or Inf")
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=training_config.gradient_clip_norm,
            )
            if not torch.isfinite(gradient_norm).item():
                raise FloatingPointError("gradient norm is NaN or Inf")
            optimizer.step()

            state.step += 1
            state.last_loss = accumulated_loss / training_config.gradient_accumulation_steps
            elapsed = time.monotonic() - invocation_start
            segment_tokens = state.tokens_seen - invocation_start_tokens
            metrics: dict[str, int | float] = {
                "step": state.step,
                "train_loss": state.last_loss,
                "perplexity": _perplexity(state.last_loss),
                "tokens_per_second": segment_tokens / max(elapsed, 1e-9),
                "tokens_seen": state.tokens_seen,
                "learning_rate": learning_rate,
                "elapsed_seconds": elapsed,
                "gradient_norm": gradient_norm.item(),
            }
            should_checkpoint = (
                state.step % training_config.checkpoint_interval == 0 or state.step == target
            )
            if validation_dataset is not None and should_checkpoint:
                validation_loss = evaluate_loss(
                    model,
                    validation_dataset,
                    micro_batch_size=training_config.micro_batch_size,
                    micro_batch_index=0,
                    device=device,
                    num_batches=validation_batches,
                )
                metrics["validation_loss"] = validation_loss
                metrics["validation_perplexity"] = _perplexity(validation_loss)
            metrics_file.write(json.dumps(metrics, sort_keys=True) + "\n")
            metrics_file.flush()

            if should_checkpoint:
                latest_checkpoint = save_checkpoint(
                    checkpoint_dir / f"step-{state.step:06d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    state,
                    model_config,
                    training_config,
                    tokenizer_sha256,
                )

    final_loss = evaluate_loss(
        model,
        dataset,
        micro_batch_size=training_config.micro_batch_size,
        micro_batch_index=state.micro_batches_seen,
        device=device,
        overfit_single_batch=overfit_single_batch,
    )
    return TrainingResult(
        state=state,
        initial_loss=initial_loss,
        final_loss=final_loss,
        elapsed_seconds=time.monotonic() - invocation_start,
        metrics_path=metrics_path,
        latest_checkpoint=latest_checkpoint,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
    )
