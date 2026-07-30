#!/usr/bin/env python3
"""Train the temporary Jay-LLM M1 tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jay_llm.tokenizer import train_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train_tokenizer(args.input, args.output, args.vocab_size)
    print(json.dumps(metadata.to_dict(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
