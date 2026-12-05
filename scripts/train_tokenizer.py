#!/usr/bin/env python3
"""Train a Jay-LLM ByteLevel BPE tokenizer from plaintext or train-split JSONL."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from jay_llm.corpus import iter_corpus_records
from jay_llm.tokenizer import train_tokenizer, train_tokenizer_from_iterator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--input-format", choices=("text", "jsonl"), default="text")
    parser.add_argument("--expected-split", choices=("train", "validation", "test"), default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_format == "jsonl":
        if args.expected_split != "train":
            raise ValueError(
                "JSONL tokenizer training requires --expected-split train; "
                "validation and test splits are forbidden"
            )

        def iterator_factory() -> Iterator[str]:
            for path in args.input:
                for record in iter_corpus_records(path, expected_split="train"):
                    yield record.text

        metadata = train_tokenizer_from_iterator(
            iterator_factory,
            args.output,
            args.vocab_size,
            source_files=args.input,
        )
    else:
        if args.expected_split is not None:
            raise ValueError("--expected-split is only valid for --input-format jsonl")
        metadata = train_tokenizer(args.input, args.output, args.vocab_size)
    print(json.dumps(metadata.to_dict(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
