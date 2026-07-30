"""Linear warmup followed by cosine learning-rate decay."""

from __future__ import annotations

import math
from typing import Any

from torch.optim import Optimizer


class WarmupCosineScheduler:
    """A small serializable per-update learning-rate scheduler."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        total_steps: int,
        warmup_steps: int,
        peak_lr: float,
        min_lr: float,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if not 0 <= warmup_steps < total_steps:
            raise ValueError("warmup_steps must be in [0, total_steps)")
        if peak_lr <= 0:
            raise ValueError("peak_lr must be positive")
        if not 0 <= min_lr <= peak_lr:
            raise ValueError("min_lr must be in [0, peak_lr]")
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.current_step = -1

    def learning_rate_at(self, step: int) -> float:
        """Return the frozen learning rate for a zero-based optimizer update."""

        if not 0 <= step < self.total_steps:
            raise ValueError("step must be in [0, total_steps)")
        if self.warmup_steps and step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        decay_updates = self.total_steps - self.warmup_steps
        if decay_updates == 1:
            return self.peak_lr
        progress = (step - self.warmup_steps) / (decay_updates - 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine

    def step(self) -> float:
        """Advance one optimizer update, apply its LR, and return it."""

        next_step = self.current_step + 1
        if next_step >= self.total_steps:
            raise RuntimeError("scheduler cannot advance beyond total_steps")
        learning_rate = self.learning_rate_at(next_step)
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        self.current_step = next_step
        return learning_rate

    def state_dict(self) -> dict[str, int | float]:
        return {
            "schema_version": 1,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "current_step": self.current_step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore progress only when the schedule definition exactly matches."""

        expected = {
            "schema_version": 1,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
        }
        observed = {key: state.get(key) for key in expected}
        if observed != expected:
            raise ValueError(f"scheduler definition mismatch: {observed} != {expected}")
        current_step = state.get("current_step")
        if not isinstance(current_step, int) or not -1 <= current_step < self.total_steps:
            raise ValueError("scheduler current_step is invalid")
        self.current_step = current_step
        if current_step >= 0:
            learning_rate = self.learning_rate_at(current_step)
            for parameter_group in self.optimizer.param_groups:
                parameter_group["lr"] = learning_rate
