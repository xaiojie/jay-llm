#!/usr/bin/env python3
"""Generate text from a complete Jay-LLM checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from jay_llm.checkpoint import load_checkpoint
from jay_llm.config import load_experiment_config
from jay_llm.device import select_device
from jay_llm.generation import generate
from jay_llm.model import GPTModel
from jay_llm.tokenizer import SPECIAL_TOKEN_IDS, load_tokenizer
from jay_llm.train import build_optimizer_and_scheduler, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    device = select_device(args.device)
    tokenizer_path = config.tokenizer_dir / "tokenizer.json"
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.model.vocab_size:
        raise ValueError("config vocab_size does not match tokenizer")

    seed_everything(config.training.seed)
    model = GPTModel(config.model).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config.training)
    state = load_checkpoint(
        args.checkpoint,
        model,
        optimizer,
        scheduler,
        config.model,
        config.training,
        tokenizer_sha256,
        map_location=device,
    )

    prompt = config.prompt if args.prompt is None else args.prompt
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids:
        prompt_ids = [SPECIAL_TOKEN_IDS["<|bos|>"]]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output_ids = generate(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        context_length=config.model.context_length,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_id=SPECIAL_TOKEN_IDS["<|eos|>"],
    )
    text = tokenizer.decode(output_ids[0].detach().cpu().tolist(), skip_special_tokens=True)
    print(
        json.dumps(
            {
                "checkpoint_step": state.step,
                "device": device.type,
                "prompt": prompt,
                "generated_text": text,
                "generated_token_count": output_ids.shape[1] - input_ids.shape[1],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
