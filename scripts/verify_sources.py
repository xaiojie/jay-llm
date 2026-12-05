#!/usr/bin/env python3
"""Verify the manually downloaded offline M2 corpus files against the tracked catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jay_llm.sources import (
    build_verification_payload,
    load_source_catalog,
    verify_sources,
    write_verification_manifest,
)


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
        default=Path("outputs/m2-pilot/manifests/source-verification.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = load_source_catalog(args.catalog)
    verified = verify_sources(catalog)
    write_verification_manifest(verified, args.output)
    payload = build_verification_payload(verified)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
