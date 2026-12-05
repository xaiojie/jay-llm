#!/usr/bin/env python3
"""Prepare normalized, deduplicated, deterministically split M2 JSONL corpora offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jay_llm.corpus import prepare_corpus
from jay_llm.sources import load_source_catalog, verify_sources


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("configs/m2-sources.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/m2-pilot/corpus"),
    )
    parser.add_argument(
        "--wikipedia-character-cap",
        type=int,
        default=12_000_000,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = load_source_catalog(args.catalog)
    verified = verify_sources(catalog)
    manifest = prepare_corpus(
        verified,
        args.output,
        wikipedia_character_cap=args.wikipedia_character_cap,
    )
    print(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
