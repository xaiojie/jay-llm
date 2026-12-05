"""Offline source catalog loading and cryptographic verification for M2."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml

SourceKind = Literal["wikimedia_xml_bz2", "gutenberg_text"]

MAX_CATALOG_BYTES = 300_000_000
ACQUISITION_DATE = "2026-07-30"
_TOP_LEVEL_KEYS = frozenset({"schema_version", "max_total_bytes", "sources"})
_SOURCE_KEYS = frozenset(
    {
        "source_id",
        "kind",
        "path",
        "url",
        "resolved_url",
        "license",
        "license_url",
        "catalog_copyright",
        "expected_bytes",
        "sha256",
        "sha1",
        "md5",
        "ebook_id",
        "title",
    }
)


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Immutable audited metadata for one manually downloaded raw file."""

    source_id: str
    kind: SourceKind
    path: Path
    url: str
    resolved_url: str
    license: str
    license_url: str
    catalog_copyright: bool | None
    expected_bytes: int
    sha256: str
    sha1: str | None
    md5: str | None
    ebook_id: int | None
    title: str | None


@dataclass(frozen=True, slots=True)
class SourceCatalog:
    """Collection of approved offline sources under a strict byte ceiling."""

    schema_version: int
    max_total_bytes: int
    sources: tuple[SourceSpec, ...]

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("source catalog schema_version must be 1")
        if self.max_total_bytes <= 0:
            raise ValueError("max_total_bytes must be positive")
        if not self.sources:
            raise ValueError("source catalog must not be empty")


@dataclass(frozen=True, slots=True)
class VerifiedSource:
    """Measured file size and digests confirmed against a SourceSpec."""

    spec: SourceSpec
    byte_count: int
    sha256: str
    sha1: str | None
    md5: str | None


def _require_nonempty_str(mapping: dict[str, Any], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"source.{key} must be a non-empty string")
    return value


def _require_https_url(mapping: dict[str, Any], key: str) -> str:
    value = _require_nonempty_str(mapping, key)
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"source.{key} must be an absolute HTTPS URL")
    return value


def _require_hex_digest(value: Any, length: int, name: str) -> str:
    if not isinstance(value, str) or len(value) != length:
        raise ValueError(f"{name} must be a {length}-character hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{name} must be a {length}-character hex digest") from error
    return value.lower()


def _resolve_contained_path(project_root: Path, raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("source.path must be a non-empty string")
    candidate = Path(raw_path)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (project_root / candidate).resolve()
    )
    allowed_root = (project_root / "data/raw/m2").resolve()
    if not resolved.is_relative_to(allowed_root) or resolved == allowed_root:
        raise ValueError(f"source path must remain inside data/raw/m2: {raw_path}")
    return resolved


def _parse_source_spec(raw: Any, project_root: Path) -> SourceSpec:
    if not isinstance(raw, dict):
        raise ValueError("each source entry must be a mapping")
    unknown_keys = set(raw) - _SOURCE_KEYS
    if unknown_keys:
        raise ValueError(f"unknown source keys: {sorted(unknown_keys)}")

    # Check path containment before missing-key errors so traversal attempts fail clearly.
    if "path" in raw:
        resolved_path = _resolve_contained_path(project_root, raw["path"])
    else:
        raise ValueError("source.path is required")

    missing_keys = _SOURCE_KEYS - set(raw)
    if missing_keys:
        raise ValueError(f"missing source keys: {sorted(missing_keys)}")

    source_id = _require_nonempty_str(raw, "source_id")
    kind = raw["kind"]
    if kind not in ("wikimedia_xml_bz2", "gutenberg_text"):
        raise ValueError(f"unsupported source kind: {kind}")

    url = _require_https_url(raw, "url")
    resolved_url = _require_https_url(raw, "resolved_url")
    license_text = _require_nonempty_str(raw, "license")
    license_url = _require_https_url(raw, "license_url")

    expected_bytes = raw["expected_bytes"]
    if (
        isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or expected_bytes <= 0
    ):
        raise ValueError(f"expected_bytes must be a positive integer for {source_id}")

    sha256 = _require_hex_digest(raw["sha256"], 64, f"{source_id}.sha256")
    catalog_copyright = raw["catalog_copyright"]
    sha1 = raw["sha1"]
    md5 = raw["md5"]
    ebook_id = raw["ebook_id"]
    title = raw["title"]

    if kind == "wikimedia_xml_bz2":
        if catalog_copyright is not None:
            raise ValueError(f"Wikipedia catalog_copyright must be null for {source_id}")
        sha1 = _require_hex_digest(sha1, 40, f"{source_id}.sha1")
        md5 = _require_hex_digest(md5, 32, f"{source_id}.md5")
        if ebook_id is not None or title is not None:
            raise ValueError(f"Wikipedia ebook_id/title must be null for {source_id}")
    else:
        if catalog_copyright is not False:
            raise ValueError(f"Gutenberg source must record catalog copyright=false: {source_id}")
        if sha1 is not None or md5 is not None:
            raise ValueError(f"Gutenberg sha1/md5 must be null for {source_id}")
        if isinstance(ebook_id, bool) or not isinstance(ebook_id, int) or ebook_id <= 0:
            raise ValueError(f"Gutenberg ebook_id must be a positive integer for {source_id}")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Gutenberg title must be a non-empty string for {source_id}")

    return SourceSpec(
        source_id=source_id,
        kind=kind,
        path=resolved_path,
        url=url,
        resolved_url=resolved_url,
        license=license_text,
        license_url=license_url,
        catalog_copyright=catalog_copyright,
        expected_bytes=expected_bytes,
        sha256=sha256,
        sha1=sha1,
        md5=md5,
        ebook_id=ebook_id,
        title=title,
    )


def load_source_catalog(path: Path) -> SourceCatalog:
    """Load and strictly validate the tracked offline M2 source catalog."""

    resolved_path = Path(path).resolve()
    with resolved_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("source catalog root must be a mapping")
    unknown_keys = set(raw) - _TOP_LEVEL_KEYS
    if unknown_keys:
        raise ValueError(f"unknown source catalog keys: {sorted(unknown_keys)}")

    schema_version = raw.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ValueError("source catalog schema_version must be 1")

    max_total_bytes = raw.get("max_total_bytes")
    if (
        isinstance(max_total_bytes, bool)
        or not isinstance(max_total_bytes, int)
        or not 0 < max_total_bytes <= MAX_CATALOG_BYTES
    ):
        raise ValueError(f"max_total_bytes must be in (0, {MAX_CATALOG_BYTES}]")

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("source catalog sources must be a non-empty list")

    config_dir = resolved_path.parent
    project_root = config_dir.parent if config_dir.name == "configs" else config_dir
    specs = tuple(_parse_source_spec(entry, project_root) for entry in raw_sources)

    source_ids = [spec.source_id for spec in specs]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("duplicate source_id in source catalog")

    wiki_sources = [spec for spec in specs if spec.kind == "wikimedia_xml_bz2"]
    gutenberg_sources = [spec for spec in specs if spec.kind == "gutenberg_text"]
    if len(wiki_sources) != 1:
        raise ValueError("source catalog must contain exactly one Wikipedia source")
    gutenberg_ids = [spec.ebook_id for spec in gutenberg_sources]
    if len(gutenberg_sources) != 6 or len(set(gutenberg_ids)) != 6:
        raise ValueError("source catalog must contain exactly six unique Gutenberg sources")

    return SourceCatalog(
        schema_version=schema_version,
        max_total_bytes=max_total_bytes,
        sources=specs,
    )


def _hash_file(path: Path, algorithms: tuple[str, ...]) -> dict[str, str]:
    digests = {name: hashlib.new(name) for name in algorithms}
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            for digest in digests.values():
                digest.update(chunk)
    return {name: digest.hexdigest() for name, digest in digests.items()}


def _validate_gutenberg(spec: SourceSpec) -> None:
    if spec.ebook_id is None or spec.title is None:
        raise ValueError(f"Gutenberg identity is incomplete for {spec.source_id}")
    if spec.catalog_copyright is not False:
        raise ValueError(
            f"Gutenberg source must record catalog copyright=false: {spec.source_id}"
        )
    text = spec.path.read_bytes().decode("utf-8", errors="strict")
    start = f"*** START OF THE PROJECT GUTENBERG EBOOK {spec.title} ***"
    end = f"*** END OF THE PROJECT GUTENBERG EBOOK {spec.title} ***"
    if f"[eBook #{spec.ebook_id}]" not in text:
        raise ValueError(f"Gutenberg ebook ID mismatch for {spec.source_id}")
    if "Language: Chinese" not in text:
        raise ValueError(f"Gutenberg language mismatch for {spec.source_id}")
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Gutenberg boundary mismatch for {spec.source_id}")
    if text.index(start) >= text.index(end):
        raise ValueError(f"Gutenberg boundaries are reversed for {spec.source_id}")


def verify_sources(catalog: SourceCatalog) -> tuple[VerifiedSource, ...]:
    """Verify byte budget, regular files, cryptographic digests, and Gutenberg markers."""

    source_ids = [spec.source_id for spec in catalog.sources]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("duplicate source_id in source catalog")

    observed_total = 0
    for spec in catalog.sources:
        if spec.path.is_symlink() or not spec.path.is_file():
            raise ValueError(f"source must be a regular non-symlink file: {spec.path}")
        observed_total += spec.path.stat().st_size
    if observed_total > catalog.max_total_bytes:
        raise ValueError(
            f"source total {observed_total} exceeds {catalog.max_total_bytes} bytes"
        )

    verified = []
    for spec in catalog.sources:
        algorithms = (
            ("sha256", "sha1", "md5") if spec.kind == "wikimedia_xml_bz2" else ("sha256",)
        )
        hashes = _hash_file(spec.path, algorithms)
        if spec.path.stat().st_size != spec.expected_bytes:
            raise ValueError(f"byte count mismatch for {spec.source_id}")
        if hashes["sha256"] != spec.sha256:
            raise ValueError(f"SHA-256 mismatch for {spec.source_id}")
        if spec.kind == "wikimedia_xml_bz2":
            if hashes["sha1"] != spec.sha1 or hashes["md5"] != spec.md5:
                raise ValueError(f"Wikimedia checksum mismatch for {spec.source_id}")
        else:
            _validate_gutenberg(spec)
        verified.append(
            VerifiedSource(
                spec=spec,
                byte_count=spec.expected_bytes,
                sha256=hashes["sha256"],
                sha1=hashes.get("sha1"),
                md5=hashes.get("md5"),
            )
        )
    return tuple(verified)


def build_verification_payload(verified: Sequence[VerifiedSource]) -> dict[str, Any]:
    """Build the deterministic JSON-serializable summary of verified sources."""

    return {
        "schema_version": 1,
        "acquisition_date": ACQUISITION_DATE,
        "source_count": len(verified),
        "total_bytes": sum(source.byte_count for source in verified),
        "sources": [
            {
                "source_id": source.spec.source_id,
                "kind": source.spec.kind,
                "path": str(source.spec.path),
                "url": source.spec.url,
                "resolved_url": source.spec.resolved_url,
                "license": source.spec.license,
                "license_url": source.spec.license_url,
                "catalog_copyright": source.spec.catalog_copyright,
                "expected_bytes": source.spec.expected_bytes,
                "byte_count": source.byte_count,
                "sha256": source.sha256,
                "sha1": source.sha1,
                "md5": source.md5,
                "ebook_id": source.spec.ebook_id,
                "title": source.spec.title,
            }
            for source in verified
        ],
    }


def write_verification_manifest(
    verified: Sequence[VerifiedSource],
    destination: Path,
) -> Path:
    """Atomically write the audited source verification manifest as sorted UTF-8 JSON."""

    output = Path(destination).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = build_verification_payload(verified)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, output)
    return output
