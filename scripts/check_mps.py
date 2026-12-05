#!/usr/bin/env python3
"""Require Apple MPS and run a real float32 Jay-LLM forward/backward/optimizer probe."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from jay_llm.config import load_experiment_config
from jay_llm.device import select_device
from jay_llm.model import GPTModel, count_parameters, language_model_loss
from jay_llm.train import seed_everything


def probe_steps(value: str) -> int:
    parsed = int(value)
    if not 1 <= parsed <= 10:
        raise argparse.ArgumentTypeError("optimizer steps must be in [1, 10]")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--full-shape", action="store_true")
    parser.add_argument("--optimizer-steps", type=probe_steps, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    device = select_device("mps")
    seed_everything(config.training.seed)
    model = GPTModel(config.model).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        betas=config.training.betas,
        weight_decay=config.training.weight_decay,
    )

    if args.full_shape:
        batch_size = config.training.micro_batch_size
        sequence_length = config.model.context_length
        accumulation_steps = config.training.gradient_accumulation_steps
    else:
        batch_size = 2
        sequence_length = min(8, config.model.context_length)
        accumulation_steps = 1

    started = time.monotonic()
    tokens_processed = 0
    last_loss = torch.tensor(0.0, device=device)
    gradients_finite = True
    grad_norm_finite = True

    for _ in range(args.optimizer_steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation_steps):
            inputs = torch.randint(
                0,
                config.model.vocab_size,
                (batch_size, sequence_length),
                dtype=torch.long,
                device=device,
            )
            targets = torch.randint(
                1,
                config.model.vocab_size,
                (batch_size, sequence_length),
                dtype=torch.long,
                device=device,
            )
            last_loss = language_model_loss(model(inputs), targets, ignore_index=0)
            if not torch.isfinite(last_loss).item():
                raise FloatingPointError("MPS probe produced non-finite loss")
            (last_loss / accumulation_steps).backward()
            tokens_processed += inputs.numel()
        gradients_finite = all(
            torch.isfinite(parameter.grad).all().item()
            for parameter in model.parameters()
            if parameter.grad is not None
        )
        if not gradients_finite:
            raise FloatingPointError("MPS probe produced non-finite gradients")
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.training.gradient_clip_norm,
        )
        grad_norm_finite = bool(torch.isfinite(gradient_norm).item())
        if not grad_norm_finite:
            raise FloatingPointError("MPS probe produced non-finite gradient norm")
        optimizer.step()

    if device.type == "mps" and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()
    elapsed = time.monotonic() - started

    probe = (torch.tensor([1.0, 2.0], device=device) * 2).cpu().tolist()
    print(
        json.dumps(
            {
                "batch_size": batch_size,
                "context_length": sequence_length,
                "device": device.type,
                "elapsed_seconds": elapsed,
                "full_shape": args.full_shape,
                "gradient_accumulation_steps": accumulation_steps,
                "gradients_finite": gradients_finite and grad_norm_finite,
                "loss": last_loss.item(),
                "mps_available": torch.backends.mps.is_available(),
                "mps_built": torch.backends.mps.is_built(),
                "optimizer_steps": args.optimizer_steps,
                "parameter_count": count_parameters(model),
                "probe": probe,
                "tokens_per_second": tokens_processed / max(elapsed, 1e-9),
                "tokens_processed": tokens_processed,
                "torch_version": torch.__version__,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
