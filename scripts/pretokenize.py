#!/usr/bin/env python3
"""Pretokenize plaintext or split-validated JSONL corpora into a uint16 shard."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from jay_llm.corpus import iter_corpus_records
from jay_llm.data import read_text_documents, write_token_shard
from jay_llm.tokenizer import load_tokenizer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-format", choices=("text", "jsonl"), default="text")
    parser.add_argument("--expected-split", choices=("train", "validation", "test"), default=None)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--min-length", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer_path = args.tokenizer.resolve()
    source_path = args.input.resolve()
    if args.input_format == "jsonl":
        if args.expected_split != args.split:
            raise ValueError("--expected-split must equal --split for JSONL")
        documents: Iterator[str] = (
            record.text
            for record in iter_corpus_records(source_path, expected_split=args.split)
        )
    else:
        if args.expected_split is not None:
            raise ValueError("--expected-split is only valid for JSONL")
        documents = iter(read_text_documents(source_path))

    tokenizer = load_tokenizer(tokenizer_path)
    manifest = write_token_shard(
        documents,
        tokenizer,
        args.output,
        split=args.split,
        tokenizer_sha256=_sha256_file(tokenizer_path),
        source_sha256=_sha256_file(source_path),
        min_length=args.min_length,
    )
    print(json.dumps(manifest.to_dict(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
