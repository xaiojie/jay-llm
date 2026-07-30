#!/usr/bin/env python3
"""Pretokenize the approved M1 text fixture into a uint16 shard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from jay_llm.data import read_text_documents, write_token_shard
from jay_llm.tokenizer import load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--min-length", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer_path = args.tokenizer.resolve()
    source_path = args.input.resolve()
    tokenizer = load_tokenizer(tokenizer_path)
    manifest = write_token_shard(
        read_text_documents(source_path),
        tokenizer,
        args.output,
        split=args.split,
        tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        min_length=args.min_length,
    )
    print(json.dumps(manifest.to_dict(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
