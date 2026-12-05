#!/usr/bin/env python3
"""Run a bounded Jay-LLM training segment from scratch or a full checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from jay_llm.config import load_experiment_config
from jay_llm.data import TokenWindowDataset, load_token_shard_manifest
from jay_llm.device import select_device
from jay_llm.model import GPTModel, count_parameters
from jay_llm.tokenizer import load_tokenizer
from jay_llm.train import seed_everything, train_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--overfit-single-batch", action="store_true")
    return parser.parse_args()


def load_dataset(
    manifest_path: Path,
    *,
    expected_split: str,
    tokenizer_sha256: str,
    context_length: int,
) -> TokenWindowDataset:
    """Load one validated token shard manifest matching split and tokenizer identity."""

    manifest = load_token_shard_manifest(manifest_path)
    if manifest.split != expected_split:
        raise ValueError(f"expected {expected_split} manifest, observed {manifest.split}")
    if manifest.tokenizer_sha256 != tokenizer_sha256:
        raise ValueError(f"{expected_split} tokenizer SHA-256 mismatch")
    return TokenWindowDataset(manifest, context_length=context_length, stride=context_length)


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    target_steps = config.training.max_steps if args.max_steps is None else args.max_steps
    if not 0 < target_steps <= config.training.max_steps:
        raise ValueError(
            f"max_steps must be in [1, {config.training.max_steps}], observed {target_steps}"
        )
    device = select_device(args.device)

    tokenizer_path = config.tokenizer_dir / "tokenizer.json"
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.model.vocab_size:
        raise ValueError(
            f"config vocab_size {config.model.vocab_size} does not match tokenizer "
            f"{tokenizer.get_vocab_size()}"
        )

    dataset = load_dataset(
        config.train_manifest,
        expected_split="train",
        tokenizer_sha256=tokenizer_sha256,
        context_length=config.model.context_length,
    )
    validation_dataset = (
        load_dataset(
            config.validation_manifest,
            expected_split="validation",
            tokenizer_sha256=tokenizer_sha256,
            context_length=config.model.context_length,
        )
        if config.validation_manifest is not None
        else None
    )

    seed_everything(config.training.seed)
    model = GPTModel(config.model)
    result = train_steps(
        model,
        dataset,
        config.model,
        config.training,
        tokenizer_sha256,
        config.output_dir,
        device=device,
        target_steps=target_steps,
        resume_path=args.resume,
        overfit_single_batch=args.overfit_single_batch,
        validation_dataset=validation_dataset,
        validation_batches=config.validation_batches,
    )
    summary = {
        "device": device.type,
        "torch_version": torch.__version__,
        "parameter_count": count_parameters(model),
        "initial_loss": result.initial_loss,
        "final_loss": result.final_loss,
        "loss_drop": result.initial_loss - result.final_loss,
        "step": result.state.step,
        "tokens_seen": result.state.tokens_seen,
        "elapsed_seconds": result.elapsed_seconds,
        "metrics_path": str(result.metrics_path),
        "latest_checkpoint": str(result.latest_checkpoint),
        "stopped_early": result.stopped_early,
        "stop_reason": result.stop_reason,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
