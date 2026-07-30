#!/usr/bin/env python3
"""Require Apple MPS and run a real float32 Jay-LLM forward/backward smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from jay_llm.config import load_experiment_config
from jay_llm.device import select_device
from jay_llm.model import GPTModel, count_parameters, language_model_loss
from jay_llm.train import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    device = select_device("mps")
    seed_everything(config.training.seed)
    model = GPTModel(config.model).to(device)
    sequence_length = min(8, config.model.context_length)
    inputs = torch.randint(
        0,
        config.model.vocab_size,
        (2, sequence_length),
        dtype=torch.long,
        device=device,
    )
    targets = torch.randint(
        1,
        config.model.vocab_size,
        (2, sequence_length),
        dtype=torch.long,
        device=device,
    )
    loss = language_model_loss(model(inputs), targets, ignore_index=0)
    loss.backward()
    gradients_finite = all(
        torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    probe = (torch.tensor([1.0, 2.0], device=device) * 2).cpu().tolist()
    print(
        json.dumps(
            {
                "device": device.type,
                "torch_version": torch.__version__,
                "mps_built": torch.backends.mps.is_built(),
                "mps_available": torch.backends.mps.is_available(),
                "parameter_count": count_parameters(model),
                "loss": loss.item(),
                "gradients_finite": gradients_finite,
                "probe": probe,
            },
            sort_keys=True,
        )
    )
    if not gradients_finite or not torch.isfinite(loss).item():
        raise FloatingPointError("MPS smoke produced non-finite loss or gradients")


if __name__ == "__main__":
    main()
