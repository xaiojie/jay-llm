import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from jay_llm.sources import (
    SourceCatalog,
    SourceSpec,
    load_source_catalog,
    verify_sources,
    write_verification_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def digest(payload: bytes, algorithm: str) -> str:
    return hashlib.new(algorithm, payload).hexdigest()


def gutenberg_payload(ebook_id: int, title: str) -> bytes:
    return (
        f"Title: {title}\r\n"
        f"Release date: January 1, 2000 [eBook #{ebook_id}]\r\n"
        "Language: Chinese\r\n"
        f"*** START OF THE PROJECT GUTENBERG EBOOK {title} ***\r\n"
        "正文内容。\r\n"
        f"*** END OF THE PROJECT GUTENBERG EBOOK {title} ***\r\n"
    ).encode()


def spec_for_payload(
    tmp_path: Path,
    payload: bytes,
    *,
    ebook_id: int = 23962,
    title: str = "西遊記",
) -> SourceSpec:
    path = tmp_path / "book.txt"
    path.write_bytes(payload)
    return SourceSpec(
        source_id=f"gutenberg-{ebook_id}",
        kind="gutenberg_text",
        path=path,
        url=f"https://www.gutenberg.org/ebooks/{ebook_id}.txt.utf-8",
        resolved_url=f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}.txt",
        license="Project Gutenberg License; underlying public-domain work",
        license_url="https://www.gutenberg.org/policy/license.html",
        catalog_copyright=False,
        expected_bytes=len(payload),
        sha256=digest(payload, "sha256"),
        sha1=None,
        md5=None,
        ebook_id=ebook_id,
        title=title,
    )


def test_verify_sources_checks_bytes_hashes_utf8_and_markers(tmp_path: Path) -> None:
    payload = gutenberg_payload(23962, "西遊記")
    path = tmp_path / "pg23962.txt"
    path.write_bytes(payload)
    spec = SourceSpec(
        source_id="gutenberg-23962",
        kind="gutenberg_text",
        path=path,
        url="https://www.gutenberg.org/ebooks/23962.txt.utf-8",
        resolved_url="https://www.gutenberg.org/cache/epub/23962/pg23962.txt",
        license="Project Gutenberg License; underlying public-domain work",
        license_url="https://www.gutenberg.org/policy/license.html",
        catalog_copyright=False,
        expected_bytes=len(payload),
        sha256=digest(payload, "sha256"),
        sha1=None,
        md5=None,
        ebook_id=23962,
        title="西遊記",
    )

    verified = verify_sources(SourceCatalog(1, 300_000_000, (spec,)))

    assert verified[0].sha256 == digest(payload, "sha256")
    assert verified[0].byte_count == len(payload)


def test_verify_sources_rejects_aggregate_before_reading_content(tmp_path: Path) -> None:
    path = tmp_path / "large.txt"
    path.write_bytes(b"x" * 11)
    spec = SourceSpec(
        source_id="too-large",
        kind="gutenberg_text",
        path=path,
        url="https://example.invalid/large",
        resolved_url="https://example.invalid/large",
        license="test",
        license_url="https://example.invalid/license",
        catalog_copyright=False,
        expected_bytes=11,
        sha256=digest(b"x" * 11, "sha256"),
        sha1=None,
        md5=None,
        ebook_id=1,
        title="测试",
    )

    with pytest.raises(ValueError, match="10 bytes"):
        verify_sources(SourceCatalog(1, 10, (spec,)))


def test_load_catalog_rejects_paths_outside_data_raw_m2(tmp_path: Path) -> None:
    catalog = tmp_path / "m2-sources.yaml"
    catalog.write_text(
        "schema_version: 1\nmax_total_bytes: 300000000\nsources:\n"
        "  - source_id: escape\n"
        "    kind: gutenberg_text\n"
        "    path: ../secret.txt\n"
        "    url: https://www.gutenberg.org/ebooks/1.txt.utf-8\n"
        "    resolved_url: https://www.gutenberg.org/cache/epub/1/pg1.txt\n"
        "    license: test\n"
        "    license_url: https://www.gutenberg.org/policy/license.html\n"
        "    catalog_copyright: false\n"
        "    expected_bytes: 10\n"
        "    sha256: " + "a" * 64 + "\n"
        "    sha1: null\n"
        "    md5: null\n"
        "    ebook_id: 1\n"
        "    title: 测试\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="data/raw/m2"):
        load_source_catalog(catalog)


def test_verify_sources_rejects_duplicate_source_ids(tmp_path: Path) -> None:
    spec = spec_for_payload(tmp_path, gutenberg_payload(23962, "西遊記"))

    with pytest.raises(ValueError, match="duplicate source_id"):
        verify_sources(SourceCatalog(1, 300_000_000, (spec, spec)))


def test_verify_sources_rejects_symlink(tmp_path: Path) -> None:
    spec = spec_for_payload(tmp_path, gutenberg_payload(23962, "西遊記"))
    link = tmp_path / "link.txt"
    link.symlink_to(spec.path)

    with pytest.raises(ValueError, match="non-symlink"):
        verify_sources(
            SourceCatalog(
                1,
                300_000_000,
                (replace(spec, path=link),),
            )
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"expected_bytes": 1}, "byte count"),
        ({"sha256": "0" * 64}, "SHA-256"),
    ],
)
def test_verify_sources_rejects_identity_mismatch(
    tmp_path: Path,
    mutation: dict[str, object],
    message: str,
) -> None:
    spec = spec_for_payload(tmp_path, gutenberg_payload(23962, "西遊記"))

    with pytest.raises(ValueError, match=message):
        verify_sources(SourceCatalog(1, 300_000_000, (replace(spec, **mutation),)))


def test_verify_sources_rejects_invalid_utf8(tmp_path: Path) -> None:
    spec = spec_for_payload(tmp_path, b"\xff")

    with pytest.raises(UnicodeDecodeError):
        verify_sources(SourceCatalog(1, 300_000_000, (spec,)))


def test_verify_sources_rejects_copyright_restricted_gutenberg(
    tmp_path: Path,
) -> None:
    spec = spec_for_payload(tmp_path, gutenberg_payload(23962, "西遊記"))

    with pytest.raises(ValueError, match="catalog copyright=false"):
        verify_sources(
            SourceCatalog(
                1,
                300_000_000,
                (replace(spec, catalog_copyright=True),),
            )
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            gutenberg_payload(23961, "西遊記").replace(b"#23961", b"#23960"),
            "ebook ID",
        ),
        (
            gutenberg_payload(23962, "西遊記").replace(
                b"*** END OF THE PROJECT GUTENBERG EBOOK",
                b"*** FINISH OF THE PROJECT GUTENBERG EBOOK",
            ),
            "boundary",
        ),
    ],
)
def test_verify_sources_rejects_gutenberg_identity_errors(
    tmp_path: Path,
    payload: bytes,
    message: str,
) -> None:
    spec = spec_for_payload(tmp_path, payload)

    with pytest.raises(ValueError, match=message):
        verify_sources(SourceCatalog(1, 300_000_000, (spec,)))


def test_verify_sources_rejects_wikimedia_checksum_mismatch(
    tmp_path: Path,
) -> None:
    payload = b"BZh91AY&SY"
    path = tmp_path / "wiki.bz2"
    path.write_bytes(payload)
    spec = SourceSpec(
        source_id="wiki",
        kind="wikimedia_xml_bz2",
        path=path,
        url="https://dumps.wikimedia.org/example",
        resolved_url="https://dumps.wikimedia.org/example",
        license="CC BY-SA 4.0 OR GFDL",
        license_url="https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
        catalog_copyright=None,
        expected_bytes=len(payload),
        sha256=digest(payload, "sha256"),
        sha1="0" * 40,
        md5=digest(payload, "md5"),
        ebook_id=None,
        title=None,
    )

    with pytest.raises(ValueError, match="Wikimedia checksum"):
        verify_sources(SourceCatalog(1, 300_000_000, (spec,)))


def test_load_m2_sources_catalog_and_write_manifest(tmp_path: Path) -> None:
    catalog = load_source_catalog(PROJECT_ROOT / "configs/m2-sources.yaml")

    assert catalog.schema_version == 1
    assert catalog.max_total_bytes == 300_000_000
    assert len(catalog.sources) == 7
    assert sum(spec.expected_bytes for spec in catalog.sources) == 263_986_609

    spec = spec_for_payload(tmp_path, gutenberg_payload(23962, "西遊記"))
    verified = verify_sources(SourceCatalog(1, 300_000_000, (spec,)))
    manifest_path = write_verification_manifest(verified, tmp_path / "manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 1
    assert manifest["acquisition_date"] == "2026-07-30"
    assert manifest["source_count"] == 1
    assert manifest["total_bytes"] == spec.expected_bytes
