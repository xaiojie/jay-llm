# Jay-LLM M2 Data and 7M Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an auditable mixed Chinese corpus pipeline, train a 24K ByteLevel BPE tokenizer, and complete a bounded MPS pretraining pilot for a randomly initialized 6,952,192-parameter Jay-LLM model.

**Architecture:** Treat the seven manually downloaded files as immutable inputs identified by a tracked source catalog and cryptographic hashes. Stream Wikipedia XML and Gutenberg chapters into normalized, provenance-rich split JSONL files, then stream those files into a train-only tokenizer and three uint16 token shards. Preserve the M1 checkpoint format while adding optional validation/test artifacts, averaged validation loss, graceful runtime stopping, and a separate M2 configuration.

**Tech Stack:** Python 3.12, PyTorch >=2.9,<3 (currently locked to 2.13), Hugging Face tokenizers >=0.21,<1, NumPy >=2.1,<3, PyYAML >=6.0.2,<7, mwparserfromhell, OpenCC, pytest, Ruff, uv, Apple MPS, Chainlit.

## Global Constraints

- Work only in /Volumes/Game/work/LLM大模型.
- Do not modify, reset, or write into either reference repository.
- Do not make project code download corpus files; all seven inputs were downloaded manually by the user.
- The seven raw inputs total 263,986,609 bytes; reject any source set above 300,000,000 bytes.
- Do not download the complete 3.3 GB Chinese Wikipedia dump.
- Preserve every M1/M1.5 artifact and keep the existing smoke UI usable.
- Use only the train split to fit the 24,000-token ByteLevel BPE tokenizer.
- Initialize the M2 model from seed 123; never load M1 weights into the 24K-vocabulary model.
- Use float32 and explicit MPS for the real pilot.
- Configure every training invocation for at most 20 minutes; combined planned pilot compute must remain below 20 minutes unless the user grants a new budget.
- Do not consume the test shard in model training or loss evaluation until the final post-training evaluation.
- Do not commit raw text, processed JSONL, token shards, metrics JSONL, or checkpoints.
- Follow red-green-refactor for every Python behavior and make one focused commit per task.

## File Map

New focused files:

- configs/m2-sources.yaml — immutable source identities, download/final URLs, catalog copyright flags, paths, licenses, byte counts, and hashes.
- configs/m2-pilot-7m.yaml — the 6,952,192-parameter model and bounded optimizer settings.
- configs/m2-prompts.json — fixed completion prompts used before and after training.
- src/jay_llm/sources.py — source catalog parsing and local-file verification.
- src/jay_llm/corpus.py — Wikipedia/Gutenberg extraction, normalization, deduplication, splitting, and JSONL manifests.
- scripts/verify_sources.py — thin offline verification CLI.
- scripts/prepare_corpus.py — thin offline corpus-preparation CLI.
- tests/test_sources.py — source-budget, hash, marker, and catalog tests.
- tests/test_corpus.py — parser, normalization, provenance, split, deduplication, and atomic-output tests.
- docs/m2-pilot-report.md — measured source, tokenizer, training, generation, and UI evidence.

Existing files to extend:

- pyproject.toml and uv.lock — add only mwparserfromhell and OpenCC processing dependencies.
- src/jay_llm/tokenizer.py and scripts/train_tokenizer.py — iterator-backed JSONL tokenizer training.
- src/jay_llm/data.py and scripts/pretokenize.py — one-pass JSONL shard writing.
- src/jay_llm/config.py — optional validation/test paths and validation batch count without changing TrainingConfig.
- src/jay_llm/train.py and scripts/train.py — averaged validation and graceful time-limit checkpointing.
- scripts/check_mps.py — bounded full-shape optimizer probe.
- tests/test_tokenizer.py, tests/test_data.py, tests/test_config.py, tests/test_model.py, tests/test_overfit.py, and tests/test_cli.py — regression and M2 tests.
- README.md, docs/data-policy.md, and THIRD_PARTY_NOTICES.md — operational and licensing documentation.

---

### Task 1: Offline Source Catalog and Verification

**Files:**

- Create: configs/m2-sources.yaml
- Create: src/jay_llm/sources.py
- Create: scripts/verify_sources.py
- Create: tests/test_sources.py
- Modify: tests/test_cli.py

**Interfaces:**

- Produces SourceSpec(source_id, kind, path, url, resolved_url, license, license_url, catalog_copyright, expected_bytes, sha256, sha1, md5, ebook_id, title).
- Produces SourceCatalog(schema_version, max_total_bytes, sources).
- Produces VerifiedSource(spec, byte_count, sha256, sha1, md5).
- Produces load_source_catalog(path: Path) -> SourceCatalog.
- Produces verify_sources(catalog: SourceCatalog) -> tuple[VerifiedSource, ...].
- Produces write_verification_manifest(verified, destination: Path) -> Path.

- [ ] **Step 1: Move the already verified Wikipedia file into the frozen directory**

Run read-only preconditions first:

    test -f data/raw/m2/gutenberg/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2
    test ! -e data/raw/m2/wikipedia/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2

Then make the narrow, recoverable move:

    mkdir -p data/raw/m2/wikipedia
    mv data/raw/m2/gutenberg/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2 data/raw/m2/wikipedia/

Verify that exactly six pg*.txt files remain under gutenberg and exactly one bz2 file exists under wikipedia.

- [ ] **Step 2: Write failing source-verification tests**

Create tests/test_sources.py with temporary files, fixed hashes, and these behaviors:

    import hashlib
    from pathlib import Path

    import pytest

    from jay_llm.sources import (
        SourceCatalog,
        SourceSpec,
        load_source_catalog,
        verify_sources,
    )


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
            "    path: ../secret.txt\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="data/raw/m2"):
            load_source_catalog(catalog)

Add dataclasses.replace to the imports and append these focused guards:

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
            verify_sources(
                SourceCatalog(1, 300_000_000, (replace(spec, **mutation),))
            )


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

- [ ] **Step 3: Run source tests and verify RED**

Run:

    uv run pytest tests/test_sources.py -q

Expected: collection fails because jay_llm.sources does not exist.

- [ ] **Step 4: Add the exact tracked source catalog**

Create configs/m2-sources.yaml with max_total_bytes 300000000 and these immutable observations. `url` is the user-facing download entry; `resolved_url` is the effective URL measured through a body-free redirect check on 2026-07-30:

    schema_version: 1
    max_total_bytes: 300000000
    sources:
      - source_id: zhwiki-20260701-p1p187712
        kind: wikimedia_xml_bz2
        path: data/raw/m2/wikipedia/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2
        url: https://dumps.wikimedia.org/zhwiki/20260701/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2
        resolved_url: https://dumps.wikimedia.org/zhwiki/20260701/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2
        license: CC BY-SA 4.0 OR GFDL
        license_url: https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use
        catalog_copyright: null
        expected_bytes: 254477992
        sha256: 9eb2b04d0a075d024e6bbebd7d2ea1e9afff0f0d8400cdffd19ca58433098b1c
        sha1: d875bd3c8a4a2ef7ad5a52ba2006279286ca42bd
        md5: 8f084ff6e23f78e5b6b9044e2c7d5356
        ebook_id: null
        title: null
      - source_id: gutenberg-23950
        kind: gutenberg_text
        path: data/raw/m2/gutenberg/pg23950.txt
        url: https://www.gutenberg.org/ebooks/23950.txt.utf-8
        resolved_url: https://www.gutenberg.org/cache/epub/23950/pg23950.txt
        license: Project Gutenberg License; underlying work public domain in the USA
        license_url: https://www.gutenberg.org/policy/license.html
        catalog_copyright: false
        expected_bytes: 1863656
        sha256: ed422e10c16c19af7ca7b09ca0320012e60776b3d7cb054769b8f7d9a19aea7d
        sha1: null
        md5: null
        ebook_id: 23950
        title: 三國志演義
      - source_id: gutenberg-23962
        kind: gutenberg_text
        path: data/raw/m2/gutenberg/pg23962.txt
        url: https://www.gutenberg.org/ebooks/23962.txt.utf-8
        resolved_url: https://www.gutenberg.org/cache/epub/23962/pg23962.txt
        license: Project Gutenberg License; underlying work public domain in the USA
        license_url: https://www.gutenberg.org/policy/license.html
        catalog_copyright: false
        expected_bytes: 2264069
        sha256: af3c9e408c0c58595b666ed9981b6fa1e9343f4bbc78309b1cb0818c32fc1f58
        sha1: null
        md5: null
        ebook_id: 23962
        title: 西遊記
      - source_id: gutenberg-24032
        kind: gutenberg_text
        path: data/raw/m2/gutenberg/pg24032.txt
        url: https://www.gutenberg.org/ebooks/24032.txt.utf-8
        resolved_url: https://www.gutenberg.org/cache/epub/24032/pg24032.txt
        license: Project Gutenberg License; underlying work public domain in the USA
        license_url: https://www.gutenberg.org/policy/license.html
        catalog_copyright: false
        expected_bytes: 853632
        sha256: 98a08c88b154cfef2e6a4436f124b1e29254839c04cf0bc4538ce1fc87610393
        sha1: null
        md5: null
        ebook_id: 24032
        title: 儒林外史
      - source_id: gutenberg-24141
        kind: gutenberg_text
        path: data/raw/m2/gutenberg/pg24141.txt
        url: https://www.gutenberg.org/ebooks/24141.txt.utf-8
        resolved_url: https://www.gutenberg.org/cache/epub/24141/pg24141.txt
        license: Project Gutenberg License; underlying work public domain in the USA
        license_url: https://www.gutenberg.org/policy/license.html
        catalog_copyright: false
        expected_bytes: 1176833
        sha256: ce0871bd42b1ac58eb8216daa59708488bfb14b1582ad0b6284c27dedfe60e4f
        sha1: null
        md5: null
        ebook_id: 24141
        title: 警世通言
      - source_id: gutenberg-24264
        kind: gutenberg_text
        path: data/raw/m2/gutenberg/pg24264.txt
        url: https://www.gutenberg.org/ebooks/24264.txt.utf-8
        resolved_url: https://www.gutenberg.org/cache/epub/24264/pg24264.txt
        license: Project Gutenberg License; underlying work public domain in the USA
        license_url: https://www.gutenberg.org/policy/license.html
        catalog_copyright: false
        expected_bytes: 2663455
        sha256: ff1526996bf4b81807651921a85e5c1c0f1d1d123c9fa4553057ba6a3ec72011
        sha1: null
        md5: null
        ebook_id: 24264
        title: 紅樓夢
      - source_id: gutenberg-25559
        kind: gutenberg_text
        path: data/raw/m2/gutenberg/pg25559.txt
        url: https://www.gutenberg.org/ebooks/25559.txt.utf-8
        resolved_url: https://www.gutenberg.org/cache/epub/25559/pg25559.txt
        license: Project Gutenberg License; underlying work public domain in the USA
        license_url: https://www.gutenberg.org/policy/license.html
        catalog_copyright: false
        expected_bytes: 686972
        sha256: 6d11c37512817cbea6fe1965392eb5e3ed133164b8a37601e5835bb6bed05ad3
        sha1: null
        md5: null
        ebook_id: 25559
        title: 中國小說史略

- [ ] **Step 5: Implement strict one-pass hashing and offline validation**

Define the immutable types and hash computation without read_bytes for the 254 MB source:

    SourceKind = Literal["wikimedia_xml_bz2", "gutenberg_text"]


    @dataclass(frozen=True, slots=True)
    class SourceSpec:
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
        spec: SourceSpec
        byte_count: int
        sha256: str
        sha1: str | None
        md5: str | None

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
            algorithms = ("sha256", "sha1", "md5") if spec.kind == "wikimedia_xml_bz2" else ("sha256",)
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

Load YAML with safe_load, reject unknown top-level/source keys, validate both URL fields as absolute HTTPS URLs, resolve relative paths from the project root derived from configs/, require exactly one Wikipedia source and six unique Gutenberg IDs, require `catalog_copyright: false` on every Gutenberg entry and null on Wikipedia, and reject every resolved path not contained by project_root/data/raw/m2.

Implement the manifest writer with a temporary sibling:

    def write_verification_manifest(
        verified: Sequence[VerifiedSource],
        destination: Path,
    ) -> Path:
        output = Path(destination).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "acquisition_date": "2026-07-30",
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
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        return output

- [ ] **Step 6: Add the thin verification CLI and CLI help test**

The script accepts:

    --catalog configs/m2-sources.yaml
    --output outputs/m2-pilot/manifests/source-verification.json

It loads, verifies, atomically writes sorted UTF-8 JSON containing acquisition_date 2026-07-30 and every observed hash, then prints the same summary to stdout. Extend the script parametrization in tests/test_cli.py to include verify_sources.py and prepare_corpus.py only after each script exists.

- [ ] **Step 7: Verify GREEN and commit**

Run:

    uv run pytest tests/test_sources.py tests/test_cli.py -q
    uv run ruff check src/jay_llm/sources.py scripts/verify_sources.py tests/test_sources.py

Expected: all selected tests pass.

Commit:

    git add configs/m2-sources.yaml src/jay_llm/sources.py scripts/verify_sources.py tests/test_sources.py tests/test_cli.py
    git commit -m "feat: add audited M2 source verification"

---

### Task 2: Streaming Wikipedia and Gutenberg Extraction

**Files:**

- Create: src/jay_llm/corpus.py
- Create: tests/test_corpus.py
- Modify: pyproject.toml
- Modify: uv.lock
- Modify: THIRD_PARTY_NOTICES.md

**Interfaces:**

- Consumes SourceSpec and VerifiedSource from Task 1.
- Produces RawDocument(document_id, source_id, title, revision_or_ebook_id, source_url, license, text).
- Produces clean_wikitext(value: str) -> str.
- Produces iter_wikipedia_documents(source: VerifiedSource) -> Iterator[RawDocument].
- Produces extract_gutenberg_body(value: str, title: str) -> str.
- Produces iter_gutenberg_documents(source: VerifiedSource, max_chunk_characters=8000) -> Iterator[RawDocument].
- Produces normalize_training_text(value: str) -> str.

- [ ] **Step 1: Write failing parser and normalization tests**

Create a tiny XML dump at test runtime so no binary fixture is committed:

    import bz2
    import hashlib
    from pathlib import Path
    from xml.etree import ElementTree

    import pytest
    from jay_llm.corpus import (
        clean_wikitext,
        extract_gutenberg_body,
        iter_gutenberg_documents,
        iter_wikipedia_documents,
        normalize_training_text,
    )
    from jay_llm.sources import SourceSpec, VerifiedSource


    def write_wiki_dump(path: Path) -> None:
        xml = """<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
        <page><title>有效页面</title><ns>0</ns><id>11</id>
        <revision><id>22</id><text>'''标题''' [[人工智能|AI]] {{模板}} &lt;ref&gt;来源&lt;/ref&gt; 正文。</text></revision>
        </page>
        <page><title>重定向</title><ns>0</ns><id>12</id><redirect title="有效页面"/>
        <revision><id>23</id><text>#REDIRECT [[有效页面]]</text></revision></page>
        <page><title>讨论:跳过</title><ns>1</ns><id>13</id>
        <revision><id>24</id><text>不应导入</text></revision></page>
        </mediawiki>"""
        path.write_bytes(bz2.compress(xml.encode()))


    def test_clean_wikitext_keeps_readable_link_text_and_removes_markup() -> None:
        cleaned = clean_wikitext(
            "'''标题''' [[人工智能|AI]] {{信息框|值}} <ref>来源</ref> [[Category:测试]]"
        )

        assert cleaned == "标题 AI"
        assert "信息框" not in cleaned
        assert "来源" not in cleaned
        assert "Category" not in cleaned


    def test_normalization_converts_traditional_nfkc_and_whitespace() -> None:
        assert normalize_training_text("  ＡＩ\r\n臺灣  資訊\n\n\n測試  ") == "AI\n台湾 资讯\n\n测试"


    def test_gutenberg_body_requires_matching_boundaries() -> None:
        payload = (
            "*** START OF THE PROJECT GUTENBERG EBOOK 西遊記 ***\n"
            "第一回  開始\n正文\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK 西遊記 ***"
        )

        assert extract_gutenberg_body(payload, "西遊記").startswith("第一回")


    def verified_source(
        path: Path,
        *,
        kind: str,
        ebook_id: int | None = None,
        title: str | None = None,
    ) -> VerifiedSource:
        payload = path.read_bytes()
        spec = SourceSpec(
            source_id="wiki" if kind == "wikimedia_xml_bz2" else f"gutenberg-{ebook_id}",
            kind=kind,
            path=path,
            url="https://example.invalid/source",
            resolved_url="https://example.invalid/source",
            license="test-license",
            license_url="https://example.invalid/license",
            catalog_copyright=False if kind == "gutenberg_text" else None,
            expected_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            sha1=hashlib.sha1(payload).hexdigest() if kind == "wikimedia_xml_bz2" else None,
            md5=hashlib.md5(payload).hexdigest() if kind == "wikimedia_xml_bz2" else None,
            ebook_id=ebook_id,
            title=title,
        )
        return VerifiedSource(
            spec=spec,
            byte_count=len(payload),
            sha256=spec.sha256,
            sha1=spec.sha1,
            md5=spec.md5,
        )


    def test_wikipedia_iterator_filters_namespace_and_redirects(
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "wiki.xml.bz2"
        write_wiki_dump(path)

        documents = list(
            iter_wikipedia_documents(
                verified_source(path, kind="wikimedia_xml_bz2")
            )
        )

        assert len(documents) == 1
        assert documents[0].document_id == "zhwiki:22"
        assert "oldid=22" in documents[0].source_url
        assert documents[0].title == "有效页面"


    def test_gutenberg_iterator_splits_oversized_unique_chapters(
        tmp_path: Path,
    ) -> None:
        title = "西遊記"
        body = "第一回  开始\n" + ("正文段落。\n" * 2_000)
        payload = (
            f"*** START OF THE PROJECT GUTENBERG EBOOK {title} ***\n"
            f"{body}"
            f"*** END OF THE PROJECT GUTENBERG EBOOK {title} ***\n"
        )
        path = tmp_path / "pg23962.txt"
        path.write_text(payload, encoding="utf-8")

        documents = list(
            iter_gutenberg_documents(
                verified_source(
                    path,
                    kind="gutenberg_text",
                    ebook_id=23962,
                    title=title,
                ),
                max_chunk_characters=8_000,
            )
        )

        assert len(documents) >= 2
        assert len({document.document_id for document in documents}) == len(documents)
        assert max(len(document.text) for document in documents) <= 8_000


    def test_gutenberg_body_rejects_missing_end_marker() -> None:
        with pytest.raises(ValueError, match="END"):
            extract_gutenberg_body(
                "*** START OF THE PROJECT GUTENBERG EBOOK 西遊記 ***\n正文",
                "西遊記",
            )


    def test_wikipedia_iterator_rejects_malformed_xml(tmp_path: Path) -> None:
        path = tmp_path / "bad.xml.bz2"
        path.write_bytes(bz2.compress(b"<mediawiki><page>"))

        with pytest.raises(ElementTree.ParseError):
            list(
                iter_wikipedia_documents(
                    verified_source(path, kind="wikimedia_xml_bz2")
                )
            )

- [ ] **Step 2: Run corpus tests and verify RED**

Run:

    uv run pytest tests/test_corpus.py -q

Expected: collection fails because jay_llm.corpus does not exist.

- [ ] **Step 3: Add bounded text-processing dependencies**

Add:

    "mwparserfromhell>=0.7,<0.8",
    "opencc-python-reimplemented>=0.1.7,<0.2",

Run:

    uv lock
    uv sync --group dev

Record mwparserfromhell as MIT and opencc-python-reimplemented/OpenCC as Apache-2.0 in THIRD_PARTY_NOTICES.md, including package names and upstream URLs. Do not copy their source into this repository.

- [ ] **Step 4: Implement streaming XML and Gutenberg parsing**

Define the raw provenance record, then use ElementTree iterparse over bz2.open and clear each page element after yielding:

    @dataclass(frozen=True, slots=True)
    class RawDocument:
        document_id: str
        source_id: str
        title: str
        revision_or_ebook_id: str
        source_url: str
        license: str
        text: str

    def _local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]


    def _child(element: ElementTree.Element, name: str) -> ElementTree.Element | None:
        return next(
            (child for child in element if _local_name(child.tag) == name),
            None,
        )


    def _required_child(
        element: ElementTree.Element,
        name: str,
    ) -> ElementTree.Element:
        child = _child(element, name)
        if child is None:
            raise ValueError(f"XML element is missing {name}")
        return child


    def _child_text(element: ElementTree.Element, name: str) -> str | None:
        child = _child(element, name)
        return None if child is None else child.text


    def _required_child_text(element: ElementTree.Element, name: str) -> str:
        value = _child_text(element, name)
        if value is None or not value.strip():
            raise ValueError(f"XML element has empty {name}")
        return value.strip()


    def iter_wikipedia_documents(source: VerifiedSource) -> Iterator[RawDocument]:
        with bz2.open(source.spec.path, "rb") as stream:
            for _, element in ElementTree.iterparse(stream, events=("end",)):
                if _local_name(element.tag) != "page":
                    continue
                namespace = _child_text(element, "ns")
                redirect = _child(element, "redirect")
                if namespace == "0" and redirect is None:
                    title = _required_child_text(element, "title")
                    revision = _required_child(element, "revision")
                    revision_id = _required_child_text(revision, "id")
                    wikitext = _child_text(revision, "text") or ""
                    yield RawDocument(
                        document_id=f"zhwiki:{revision_id}",
                        source_id=source.spec.source_id,
                        title=title,
                        revision_or_ebook_id=revision_id,
                        source_url=(
                            "https://zh.wikipedia.org/w/index.php?"
                            f"title={quote(title.replace(' ', '_'))}&oldid={revision_id}"
                        ),
                        license=source.spec.license,
                        text=clean_wikitext(wikitext),
                    )
                element.clear()

For clean_wikitext, remove templates, ref/gallery/math/table tags, comments, category/file links, and HTML tables before calling strip_code(normalize=True, collapse=True). Preserve the display text of ordinary wikilinks and external links.

For Gutenberg, decode with strict UTF-8, slice between the exact START/END lines, find headings with:

    ^第[〇零一二三四五六七八九十百千两兩\d]+[回卷篇章][^\n]*$

Split oversized chapters on paragraph boundaries into chunks of at most 8,000 normalized characters. Construct IDs as gutenberg:{ebook_id}:chapter:{chapter_index}:chunk:{chunk_index} and source URLs as https://www.gutenberg.org/ebooks/{ebook_id}.

- [ ] **Step 5: Verify GREEN and commit**

Run:

    uv run pytest tests/test_corpus.py -q
    uv run ruff check src/jay_llm/corpus.py tests/test_corpus.py
    uv run python -m compileall -q src/jay_llm/corpus.py

Expected: all selected checks pass.

Commit:

    git add pyproject.toml uv.lock THIRD_PARTY_NOTICES.md src/jay_llm/corpus.py tests/test_corpus.py
    git commit -m "feat: add streaming Chinese corpus extraction"

---

### Task 3: Provenance-Rich Normalization, Deduplication, and Splits

**Files:**

- Modify: src/jay_llm/corpus.py
- Modify: tests/test_corpus.py
- Create: scripts/prepare_corpus.py
- Modify: tests/test_cli.py

**Interfaces:**

- Consumes RawDocument iterators from Task 2 and split_name from jay_llm.data.
- Produces CorpusRecord(document_id, source_id, title, revision_or_ebook_id, source_url, license, split, text_sha256, character_count, text).
- Produces CorpusManifest with source/split counts, character counts, reject reasons, file hashes, and aggregate totals.
- Produces prepare_document_streams(literature, wikipedia, output_dir, wikipedia_character_cap=12_000_000) -> CorpusManifest.
- Produces prepare_corpus(verified_sources, output_dir, wikipedia_character_cap=12_000_000) -> CorpusManifest.
- Produces iter_corpus_records(path: Path, expected_split: SplitName | None = None) -> Iterator[CorpusRecord].

- [ ] **Step 1: Add failing split, deduplication, cap, and manifest tests**

Import json, pytest, jay_llm.corpus as corpus_module, split_name from jay_llm.data, and the Task 3 corpus interfaces. Append tests using in-memory RawDocument objects:

    def raw(document_id: str, source_id: str, text: str) -> RawDocument:
        return RawDocument(
            document_id=document_id,
            source_id=source_id,
            title=document_id,
            revision_or_ebook_id=document_id,
            source_url=f"https://example.invalid/{document_id}",
            license="test-license",
            text=text,
        )


    def id_for_split(target: str, prefix: str) -> str:
        for index in range(10_000):
            candidate = f"{prefix}:{target}:{index}"
            if split_name(candidate) == target:
                return candidate
        raise AssertionError(f"could not locate {target} split ID")


    def test_prepare_streams_normalizes_deduplicates_and_keeps_provenance(
        tmp_path: Path,
    ) -> None:
        literature = [
            raw(id_for_split("train", "book"), "book", "繁體內容" * 60),
            raw("book:duplicate", "book", "繁體內容" * 60),
        ]
        wikipedia = [
            raw(id_for_split("train", "wiki"), "wiki", "百科內容" * 80),
            raw(id_for_split("validation", "wiki"), "wiki", "第二篇內容" * 80),
            raw(id_for_split("test", "wiki"), "wiki", "第三篇內容" * 80),
        ]

        manifest = prepare_document_streams(
            literature,
            wikipedia,
            tmp_path,
            wikipedia_character_cap=10_000,
        )
        records = [
            record
            for split in ("train", "validation", "test")
            for record in iter_corpus_records(tmp_path / f"{split}.jsonl", split)
        ]

        assert len([record for record in records if record.source_id == "book"]) == 1
        assert all("繁体" in record.text or record.source_id == "wiki" for record in records)
        assert all(len(record.text_sha256) == 64 for record in records)
        assert manifest.rejected_by_reason["exact_duplicate"] == 1
        assert sum(manifest.split_document_counts.values()) == len(records)


    def test_prepare_streams_stops_wikipedia_at_character_cap(tmp_path: Path) -> None:
        literature = [
            raw(id_for_split(split, f"book-{split}"), "book", f"文学正文{split}" * 60)
            for split in ("train", "validation", "test")
        ]
        wikipedia = [
            raw(f"wiki:{index}", "wiki", f"百科{index}" * 80)
            for index in range(20)
        ]

        manifest = prepare_document_streams(
            literature,
            wikipedia,
            tmp_path,
            wikipedia_character_cap=1_000,
        )

        assert manifest.source_character_counts["wiki"] <= 1_000
        assert manifest.rejected_by_reason["wikipedia_character_cap"] >= 1


    def test_iter_corpus_records_rejects_split_mismatch(tmp_path: Path) -> None:
        path = tmp_path / "train.jsonl"
        path.write_text(
            json.dumps(
                {
                    "document_id": "x",
                    "source_id": "s",
                    "title": "t",
                    "revision_or_ebook_id": "r",
                    "source_url": "https://example.invalid",
                    "license": "test",
                    "split": "validation",
                    "text_sha256": "a" * 64,
                    "character_count": 3,
                    "text": "正文内容",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="expected train"):
            list(iter_corpus_records(path, expected_split="train"))

Append these remaining boundary tests:

    @pytest.mark.parametrize("target", ["train", "validation", "test"])
    def test_split_fixture_ids_are_deterministic(target: str) -> None:
        document_id = id_for_split(target, "stable")

        assert split_name(document_id) == target
        assert split_name(document_id) == target


    def test_prepare_streams_filters_short_text_and_preserves_mixed_text(
        tmp_path: Path,
    ) -> None:
        literature = [
            raw(
                id_for_split(split, f"literature-{split}"),
                "book",
                f"合格文学正文{split}" * 60,
            )
            for split in ("train", "validation", "test")
        ]
        wikipedia = [
            raw("wiki:short", "wiki", "太短"),
            raw("wiki:mixed", "wiki", "AI 与中文 mixed text 共同出现。" * 40),
        ]

        manifest = prepare_document_streams(
            literature,
            wikipedia,
            tmp_path,
            wikipedia_character_cap=10_000,
        )
        records = [
            record
            for split in ("train", "validation", "test")
            for record in iter_corpus_records(tmp_path / f"{split}.jsonl", split)
        ]

        assert manifest.rejected_by_reason["empty_or_short"] == 1
        assert any("AI 与中文 mixed text" in record.text for record in records)


    def test_prepare_streams_removes_temporary_files_after_write_failure(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        documents = [
            raw(
                id_for_split(split, f"failure-{split}"),
                "book",
                f"故障测试正文{split}" * 60,
            )
            for split in ("train", "validation", "test")
        ]
        calls = 0
        original = corpus_module._write_record

        def fail_on_second_write(handle, record) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated write failure")
            original(handle, record)

        monkeypatch.setattr(corpus_module, "_write_record", fail_on_second_write)

        with pytest.raises(OSError, match="simulated"):
            prepare_document_streams(documents, (), tmp_path)

        assert list(tmp_path.iterdir()) == []


    def test_prepare_streams_rejects_empty_split(tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="split"):
            prepare_document_streams(
                [raw("only-one", "book", "唯一正文" * 60)],
                (),
                tmp_path,
            )

- [ ] **Step 2: Run focused tests and verify RED**

Run:

    uv run pytest tests/test_corpus.py -q

Expected: failures report missing prepare_document_streams, CorpusRecord, and iter_corpus_records.

- [ ] **Step 3: Implement one-pass normalized record writing**

Define the persisted types. Normalize each RawDocument, hash the normalized text, and keep only the 32-byte hashes in the deduplication set:

    @dataclass(frozen=True, slots=True)
    class CorpusRecord:
        document_id: str
        source_id: str
        title: str
        revision_or_ebook_id: str
        source_url: str
        license: str
        split: SplitName
        text_sha256: str
        character_count: int
        text: str


    @dataclass(frozen=True, slots=True)
    class CorpusManifest:
        schema_version: int
        document_count: int
        character_count: int
        split_document_counts: dict[str, int]
        split_character_counts: dict[str, int]
        source_document_counts: dict[str, int]
        source_character_counts: dict[str, int]
        rejected_by_reason: dict[str, int]
        files: dict[str, dict[str, str | int]]

    def _prepare_record(document: RawDocument) -> CorpusRecord | None:
        text = normalize_training_text(document.text)
        if len(text) < 200:
            return None
        text_sha256 = hashlib.sha256(text.encode()).hexdigest()
        split = split_name(document.document_id)
        return CorpusRecord(
            document_id=document.document_id,
            source_id=document.source_id,
            title=document.title,
            revision_or_ebook_id=document.revision_or_ebook_id,
            source_url=document.source_url,
            license=document.license,
            split=split,
            text_sha256=text_sha256,
            character_count=len(text),
            text=text,
        )


    def _write_record(handle: TextIO, record: CorpusRecord) -> None:
        handle.write(
            json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n"
        )

Open train.jsonl, validation.jsonl, and test.jsonl as temporary files beside their final destinations. Process all Gutenberg records first. Set the effective Wikipedia budget to:

    min(wikipedia_character_cap, literature_accepted_characters * 4)

Then consume Wikipedia records until accepting the next record would exceed that budget. Track rejections separately as empty_or_short, exact_duplicate, extraction_empty, and wikipedia_character_cap. Flush and fsync all three files, ensure all splits are nonempty, atomically replace final paths, then hash each final JSONL in chunks and atomically write corpus.manifest.json.

The manifest schema must include:

    {
      "schema_version": 1,
      "document_count": 123,
      "character_count": 456,
      "split_document_counts": {"train": 1, "validation": 1, "test": 1},
      "split_character_counts": {"train": 1, "validation": 1, "test": 1},
      "source_document_counts": {"source-id": 1},
      "source_character_counts": {"source-id": 1},
      "rejected_by_reason": {"exact_duplicate": 0},
      "files": {
        "train": {"file": "train.jsonl", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "byte_count": 1},
        "validation": {"file": "validation.jsonl", "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "byte_count": 1},
        "test": {"file": "test.jsonl", "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", "byte_count": 1}
      }
    }

iter_corpus_records must stream line by line, reject blank lines, malformed JSON, missing or extra keys, character-count/hash mismatches, invalid split names, and expected_split mismatches.

- [ ] **Step 4: Add the offline preparation CLI**

scripts/prepare_corpus.py accepts:

    --catalog configs/m2-sources.yaml
    --output outputs/m2-pilot/corpus
    --wikipedia-character-cap 12000000

It calls load_source_catalog, verify_sources, and prepare_corpus; it prints the complete measured manifest JSON. It performs no HTTP request and has no download option.

- [ ] **Step 5: Verify GREEN and commit**

Run:

    uv run pytest tests/test_corpus.py tests/test_sources.py tests/test_cli.py -q
    uv run ruff check src/jay_llm/corpus.py scripts/prepare_corpus.py tests/test_corpus.py

Expected: all selected tests pass, and no test accesses the network.

Commit:

    git add src/jay_llm/corpus.py scripts/prepare_corpus.py tests/test_corpus.py tests/test_cli.py
    git commit -m "feat: add deterministic M2 corpus splits"

---

### Task 4: Train-Only Streaming Tokenizer

**Files:**

- Modify: src/jay_llm/tokenizer.py
- Modify: scripts/train_tokenizer.py
- Modify: tests/test_tokenizer.py
- Modify: tests/test_cli.py

**Interfaces:**

- Consumes iter_corpus_records from Task 3.
- Preserves train_tokenizer(input_paths, output_dir, vocab_size) -> TokenizerMetadata for M1.
- Produces train_tokenizer_from_iterator(iterator_factory, output_dir, vocab_size, *, source_files) -> TokenizerMetadata.
- Extends scripts/train_tokenizer.py with --input-format text|jsonl and --expected-split train.

- [ ] **Step 1: Add failing iterator and train-only tests**

Append:

    from collections.abc import Iterator

    from jay_llm.corpus import CorpusRecord
    from jay_llm.tokenizer import train_tokenizer_from_iterator


    def test_streaming_tokenizer_reopens_iterator_for_training_and_stats(
        tmp_path: Path,
    ) -> None:
        calls = 0

        def texts() -> Iterator[str]:
            nonlocal calls
            calls += 1
            yield "中文训练语料。"
            yield "Jay-LLM streaming tokenizer."

        source = tmp_path / "train.jsonl"
        source.write_text("{}\n", encoding="utf-8")

        metadata = train_tokenizer_from_iterator(
            texts,
            tmp_path / "tokenizer",
            vocab_size=280,
            source_files=[source],
        )

        assert calls == 2
        assert metadata.vocab_size == 280
        assert metadata.unk_count == 0
        assert metadata.character_count == len("中文训练语料。Jay-LLM streaming tokenizer.")


    def test_jsonl_tokenizer_input_rejects_validation_records(tmp_path: Path) -> None:
        record = {
            "document_id": "validation:1",
            "source_id": "test",
            "title": "test",
            "revision_or_ebook_id": "1",
            "source_url": "https://example.invalid",
            "license": "test",
            "split": "validation",
            "text_sha256": hashlib.sha256("足够长的验证正文".encode()).hexdigest(),
            "character_count": len("足够长的验证正文"),
            "text": "足够长的验证正文",
        }
        path = tmp_path / "validation.jsonl"
        path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="expected train"):
            list(iter_corpus_records(path, expected_split="train"))

Keep every existing M1 tokenizer test unchanged to prove the plaintext path remains compatible.

- [ ] **Step 2: Run tokenizer tests and verify RED**

Run:

    uv run pytest tests/test_tokenizer.py -q

Expected: collection fails because train_tokenizer_from_iterator is missing.

- [ ] **Step 3: Refactor tokenizer training around a repeatable iterator factory**

Use Tokenizer.train_from_iterator and a second pass for measured statistics:

    TextIteratorFactory = Callable[[], Iterator[str]]


    def _new_bytelevel_bpe(vocab_size: int) -> tuple[Tokenizer, BpeTrainer]:
        tokenizer = Tokenizer(BPE(unk_token="<|unk|>", byte_fallback=True))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=1,
            show_progress=False,
            special_tokens=list(SPECIAL_TOKEN_IDS),
            initial_alphabet=ByteLevel.alphabet(),
        )
        return tokenizer, trainer


    def _validate_special_ids_and_vocab(tokenizer: Tokenizer, vocab_size: int) -> None:
        observed = {
            token: tokenizer.token_to_id(token)
            for token in SPECIAL_TOKEN_IDS
        }
        if observed != SPECIAL_TOKEN_IDS:
            raise RuntimeError(
                f"special token IDs drifted: expected {SPECIAL_TOKEN_IDS}, observed {observed}"
            )
        if tokenizer.get_vocab_size() != vocab_size:
            raise RuntimeError(
                f"tokenizer produced {tokenizer.get_vocab_size()} tokens, "
                f"expected {vocab_size}"
            )


    def _save_tokenizer(tokenizer: Tokenizer, output_dir: Path) -> Path:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        tokenizer_path = destination / "tokenizer.json"
        tokenizer.save(str(tokenizer_path), pretty=True)
        return tokenizer_path


    def train_tokenizer_from_iterator(
        iterator_factory: TextIteratorFactory,
        output_dir: Path,
        vocab_size: int,
        *,
        source_files: Sequence[Path],
    ) -> TokenizerMetadata:
        paths = _validate_inputs(source_files, vocab_size)
        tokenizer, trainer = _new_bytelevel_bpe(vocab_size)
        tokenizer.train_from_iterator(iterator_factory(), trainer=trainer)
        _validate_special_ids_and_vocab(tokenizer, vocab_size)
        tokenizer_path = _save_tokenizer(tokenizer, output_dir)

        character_count = 0
        token_count = 0
        unk_count = 0
        for text in iterator_factory():
            character_count += len(text)
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            token_count += len(ids)
            unk_count += ids.count(SPECIAL_TOKEN_IDS["<|unk|>"])
        if character_count == 0 or token_count == 0:
            raise RuntimeError("tokenizer source produced no text or tokens")
        tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        metadata = TokenizerMetadata(
            schema_version=1,
            tokenizer_type="bytelevel_bpe",
            tokenizers_version=tokenizers_version,
            requested_vocab_size=vocab_size,
            vocab_size=tokenizer.get_vocab_size(),
            special_token_ids=dict(SPECIAL_TOKEN_IDS),
            source_files=[path.name for path in paths],
            source_sha256=_combined_source_sha256(paths),
            tokenizer_sha256=tokenizer_sha256,
            character_count=character_count,
            token_count=token_count,
            unk_count=unk_count,
            character_coverage=(character_count - unk_count) / character_count,
            compression_ratio=character_count / token_count,
        )
        metadata_path = Path(output_dir) / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        return metadata

Refactor _combined_source_sha256 to read source files in 1 MiB chunks. Keep train_tokenizer as a wrapper whose factory yields each complete plaintext file, so current M1 metadata and special IDs remain valid.

- [ ] **Step 4: Extend the CLI without adding a second tokenizer script**

For --input-format jsonl, build:

    def iterator_factory() -> Iterator[str]:
        for path in args.input:
            for record in iter_corpus_records(path, expected_split=args.expected_split):
                yield record.text

Require --expected-split train for JSONL and reject validation/test. For --input-format text, preserve the existing behavior and reject --expected-split.

- [ ] **Step 5: Verify GREEN and commit**

Run:

    uv run pytest tests/test_tokenizer.py tests/test_cli.py -q
    uv run ruff check src/jay_llm/tokenizer.py scripts/train_tokenizer.py tests/test_tokenizer.py

Expected: M1 and new streaming tokenizer tests pass.

Commit:

    git add src/jay_llm/tokenizer.py scripts/train_tokenizer.py tests/test_tokenizer.py tests/test_cli.py
    git commit -m "feat: train M2 tokenizer from streamed JSONL"

---

### Task 5: One-Pass Token Shards for All Three Splits

**Files:**

- Modify: src/jay_llm/data.py
- Modify: scripts/pretokenize.py
- Modify: tests/test_data.py
- Modify: tests/test_cli.py

**Interfaces:**

- Preserves normalize_documents and write_token_shard public call shapes for M1.
- Changes write_token_shard internals to normalize, hash-deduplicate, encode, and write each document in one pass.
- Extends scripts/pretokenize.py with --input-format text|jsonl and --expected-split train|validation|test.
- Consumes iter_corpus_records from Task 3 for JSONL input.

- [ ] **Step 1: Add failing streaming and split-safety tests**

Add hashlib and json imports, add normalize_document to the jay_llm.data import list, import iter_corpus_records from jay_llm.corpus, then append:

    def test_normalize_document_handles_one_value_without_building_a_list() -> None:
        assert normalize_document("  ＡＢＣ  ") == "ABC"
        assert normalize_document(" ", min_length=1) is None


    def write_valid_corpus_record(path: Path, *, split: str, text: str) -> None:
        payload = {
            "document_id": f"{split}:1",
            "source_id": "fixture",
            "title": "fixture",
            "revision_or_ebook_id": "1",
            "source_url": "https://example.invalid/fixture",
            "license": "test",
            "split": split,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "character_count": len(text),
            "text": text,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


    class SinglePassDocuments:
        def __init__(self, values: list[str]) -> None:
            self.values = values
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1
            if self.iterations > 1:
                raise AssertionError("document source was iterated twice")
            yield from self.values


    def test_shard_writer_consumes_source_once_and_deduplicates_by_hash(
        tmp_path: Path,
        trained_tokenizer,
    ) -> None:
        tokenizer, metadata = trained_tokenizer
        documents = SinglePassDocuments(["第一篇文档", "第一篇文档", "第二篇文档"])

        manifest = write_token_shard(
            documents,
            tokenizer,
            tmp_path / "train.bin",
            split="train",
            tokenizer_sha256=metadata.tokenizer_sha256,
        )

        assert documents.iterations == 1
        assert manifest.document_count == 2


    def test_jsonl_shard_input_cannot_claim_a_different_split(tmp_path: Path) -> None:
        path = tmp_path / "validation.jsonl"
        write_valid_corpus_record(path, split="validation", text="验证集正文" * 60)

        with pytest.raises(ValueError, match="expected train"):
            list(iter_corpus_records(path, expected_split="train"))


    def test_shard_writer_cleans_up_after_generator_failure(
        tmp_path: Path,
        trained_tokenizer,
    ) -> None:
        tokenizer, metadata = trained_tokenizer
        before = set(tmp_path.iterdir())

        def failing_documents():
            yield "第一篇有效文档"
            raise OSError("simulated source failure")

        with pytest.raises(OSError, match="simulated"):
            write_token_shard(
                failing_documents(),
                tokenizer,
                tmp_path / "train.bin",
                split="train",
                tokenizer_sha256=metadata.tokenizer_sha256,
            )

        assert not (tmp_path / "train.bin").exists()
        assert not (tmp_path / "train.manifest.json").exists()
        assert set(tmp_path.iterdir()) == before

Keep the existing EOS, uint16, byte-count, label-shift, and manifest-corruption tests unchanged.

- [ ] **Step 2: Run focused tests and verify RED**

Run:

    uv run pytest tests/test_data.py -q

Expected: collection fails because normalize_document does not exist.

- [ ] **Step 3: Implement per-document normalization and hash-only deduplication**

Extract:

    def normalize_document(document: str, min_length: int = 1) -> str | None:
        if min_length <= 0:
            raise ValueError("min_length must be positive")
        text = unicodedata.normalize("NFKC", document).strip()
        return text if len(text) >= min_length else None

Make normalize_documents call normalize_document and retain its current list return type. Rewrite write_token_shard so it never calls normalize_documents:

    observed_hashes: set[str] = set()
    document_count = 0
    normalized_character_count = 0
    token_count = 0
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            for document in documents:
                text = normalize_document(document, min_length)
                if text is None:
                    continue
                text_hash = hashlib.sha256(text.encode()).hexdigest()
                if text_hash in observed_hashes:
                    continue
                observed_hashes.add(text_hash)
                token_ids = encode_document(tokenizer, text)
                if min(token_ids) < 0 or max(token_ids) > 65_535:
                    raise ValueError("token ID does not fit in uint16")
                np.asarray(token_ids, dtype="<u2").tofile(temporary)
                document_count += 1
                normalized_character_count += len(text)
                token_count += len(token_ids)
            if document_count == 0:
                raise ValueError("no documents remain after normalization")
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

Populate TokenShardManifest from counters rather than len(normalized). Keep atomic manifest replacement and all existing validation.

- [ ] **Step 4: Extend pretokenize.py for corpus JSONL**

Add:

    --input-format text|jsonl
    --expected-split train|validation|test

For JSONL, require expected_split to equal --split and stream record.text:

    if args.input_format == "jsonl":
        if args.expected_split != args.split:
            raise ValueError("--expected-split must equal --split for JSONL")
        documents = (
            record.text
            for record in iter_corpus_records(args.input, expected_split=args.split)
        )
    else:
        if args.expected_split is not None:
            raise ValueError("--expected-split is only valid for JSONL")
        documents = iter(read_text_documents(args.input))

Hash the exact input file in 1 MiB chunks instead of read_bytes, and pass that SHA-256 as source_sha256.

- [ ] **Step 5: Verify GREEN and commit**

Run:

    uv run pytest tests/test_data.py tests/test_cli.py -q
    uv run ruff check src/jay_llm/data.py scripts/pretokenize.py tests/test_data.py

Expected: all M1 and M2 data tests pass.

Commit:

    git add src/jay_llm/data.py scripts/pretokenize.py tests/test_data.py tests/test_cli.py
    git commit -m "feat: stream M2 token shards"

---

### Task 6: Optional Validation Artifacts and Graceful Bounded Training

**Files:**

- Modify: src/jay_llm/config.py
- Modify: src/jay_llm/train.py
- Modify: scripts/train.py
- Modify: tests/test_config.py
- Modify: tests/test_overfit.py
- Modify: tests/test_cli.py

**Interfaces:**

- Extends ExperimentConfig with validation_manifest: Path | None, test_manifest: Path | None, and validation_batches: int, all defaulting to None/None/1.
- Leaves ModelConfig and TrainingConfig fields unchanged so existing M1 checkpoints remain strictly compatible.
- Extends evaluate_loss(model, dataset, *, micro_batch_size, micro_batch_index, device, overfit_single_batch=False, num_batches=1) -> float.
- Extends TrainingResult with stopped_early: bool and stop_reason: str | None.
- Extends train_steps with validation_batches: int = 1.
- scripts/train.py loads only train and optional validation shards; it never opens test_manifest.

- [ ] **Step 1: Add failing optional-config tests**

Append this exact helper and tests:

    def write_experiment_yaml(
        tmp_path: Path,
        *,
        validation_manifest: str,
        test_manifest: str,
        validation_batches: int,
    ) -> Path:
        path = tmp_path / "experiment.yaml"
        path.write_text(
            f"""schema_version: 1
    model:
      vocab_size: 64
      context_length: 8
      embedding_dim: 32
      num_layers: 1
      num_heads: 4
      ffn_hidden_dim: 64
      dropout: 0.0
      qkv_bias: false
      tie_input_output_embeddings: false
    training:
      learning_rate: 0.001
      min_lr_ratio: 0.1
      warmup_ratio: 0.0
      weight_decay: 0.0
      betas: [0.9, 0.95]
      gradient_clip_norm: 1.0
      micro_batch_size: 1
      gradient_accumulation_steps: 1
      max_steps: 2
      max_runtime_minutes: 1.0
      seed: 123
      checkpoint_interval: 1
    paths:
      tokenizer_dir: tokenizer
      train_manifest: data/train.manifest.json
      validation_manifest: {validation_manifest}
      test_manifest: {test_manifest}
      output_dir: run
    evaluation:
      validation_batches: {validation_batches}
    prompt: Jay-LLM
    """,
            encoding="utf-8",
        )
        return path

    def test_config_loads_optional_validation_test_and_evaluation_values(
        tmp_path: Path,
    ) -> None:
        path = write_experiment_yaml(
            tmp_path,
            validation_manifest="data/validation.manifest.json",
            test_manifest="data/test.manifest.json",
            validation_batches=16,
        )

        config = load_experiment_config(path)

        assert config.validation_manifest == tmp_path / "data/validation.manifest.json"
        assert config.test_manifest == tmp_path / "data/test.manifest.json"
        assert config.validation_batches == 16


    def test_existing_smoke_config_keeps_optional_defaults() -> None:
        config = load_experiment_config(PROJECT_ROOT / "configs/smoke.yaml")

        assert config.validation_manifest is None
        assert config.test_manifest is None
        assert config.validation_batches == 1


    @pytest.mark.parametrize("value", [0, -1])
    def test_config_rejects_nonpositive_validation_batches(
        tmp_path: Path,
        value: int,
    ) -> None:
        path = write_experiment_yaml(
            tmp_path,
            validation_manifest="data/validation.manifest.json",
            test_manifest="data/test.manifest.json",
            validation_batches=value,
        )

        with pytest.raises(ValueError, match="validation_batches"):
            load_experiment_config(path)


    def test_config_rejects_non_mapping_evaluation(tmp_path: Path) -> None:
        path = write_experiment_yaml(
            tmp_path,
            validation_manifest="data/validation.manifest.json",
            test_manifest="data/test.manifest.json",
            validation_batches=16,
        )
        text = path.read_text(encoding="utf-8")
        path.write_text(
            text.replace(
                "evaluation:\n  validation_batches: 16",
                "evaluation: []",
            ),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="evaluation"):
            load_experiment_config(path)

- [ ] **Step 2: Add failing averaged-validation and graceful-time-limit tests**

Append to tests/test_overfit.py:

    class AlternatingPatternDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __init__(self) -> None:
            self.examples = (
                (
                    torch.tensor([4, 5, 6, 7, 4, 5, 6, 7]),
                    torch.tensor([5, 6, 7, 4, 5, 6, 7, 4]),
                ),
                (
                    torch.tensor([8, 9, 10, 11, 8, 9, 10, 11]),
                    torch.tensor([9, 10, 11, 8, 9, 10, 11, 8]),
                ),
            )

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
            inputs, targets = self.examples[index]
            return inputs.clone(), targets.clone()


    def test_evaluate_loss_averages_requested_batches() -> None:
        torch.manual_seed(123)
        config = model_config()
        model = GPTModel(config)
        dataset = AlternatingPatternDataset()

        first = evaluate_loss(
            model,
            dataset,
            micro_batch_size=1,
            micro_batch_index=0,
            device=torch.device("cpu"),
            num_batches=1,
        )
        second = evaluate_loss(
            model,
            dataset,
            micro_batch_size=1,
            micro_batch_index=1,
            device=torch.device("cpu"),
            num_batches=1,
        )
        first_two = evaluate_loss(
            model,
            dataset,
            micro_batch_size=1,
            micro_batch_index=0,
            device=torch.device("cpu"),
            num_batches=2,
        )

        assert first_two == pytest.approx((first + second) / 2)


    def test_runtime_limit_returns_and_saves_completed_step(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        clock = iter((0.0, 0.0, 0.0, 120.0, 120.0, 120.0))
        monkeypatch.setattr("jay_llm.train.time.monotonic", lambda: next(clock))
        settings = training_config(max_steps=2, checkpoint_interval=2)

        result = train_steps(
            GPTModel(model_config()),
            RepeatedPatternDataset(),
            model_config(),
            settings,
            TOKENIZER_SHA,
            tmp_path,
            device=torch.device("cpu"),
            target_steps=2,
        )

        assert result.state.step == 1
        assert result.stopped_early
        assert result.stop_reason == "max_runtime_minutes"
        assert result.latest_checkpoint.name == "step-000001.pt"

Use two dataset items with different target patterns in the averaged-loss test so the expected value is the arithmetic mean of two separately measured one-batch losses, not two copies of first.

- [ ] **Step 3: Run focused tests and verify RED**

Run:

    uv run pytest tests/test_config.py tests/test_overfit.py -q

Expected: failures report missing optional fields, num_batches, and graceful TrainingResult fields.

- [ ] **Step 4: Extend ExperimentConfig without changing checkpointed training settings**

Place optional fields after prompt so existing direct constructors remain valid:

    @dataclass(frozen=True, slots=True)
    class ExperimentConfig:
        model: ModelConfig
        training: TrainingConfig
        tokenizer_dir: Path
        train_manifest: Path
        output_dir: Path
        prompt: str
        validation_manifest: Path | None = None
        test_manifest: Path | None = None
        validation_batches: int = 1

Read optional path keys with:

    def _optional_resolved_path(
        project_root: Path,
        paths: dict[str, Any],
        key: str,
    ) -> Path | None:
        value = paths.get(key)
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise ValueError(f"paths.{key} must be null or a non-empty string")
        path = Path(value)
        return path if path.is_absolute() else project_root / path

Treat an absent evaluation section as validation_batches 1. If present, require exactly validation_batches with a positive integer value.

- [ ] **Step 5: Average deterministic validation batches**

Implement:

    def evaluate_loss(
        model: nn.Module,
        dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
        *,
        micro_batch_size: int,
        micro_batch_index: int,
        device: torch.device,
        overfit_single_batch: bool = False,
        num_batches: int = 1,
    ) -> float:
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")
        losses = []
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                for offset in range(num_batches):
                    inputs, targets = _batch_at(
                        dataset,
                        micro_batch_size=micro_batch_size,
                        micro_batch_index=micro_batch_index + offset,
                        overfit_single_batch=overfit_single_batch,
                    )
                    losses.append(_loss_for_batch(model, inputs, targets, device).item())
        finally:
            model.train(was_training)
        return sum(losses) / len(losses)

Pass validation_batches only to validation evaluation. Keep initial/final train loss at one batch for M1 compatibility.

- [ ] **Step 6: Replace TimeoutError with an atomic early-stop checkpoint**

Add stopped_early and stop_reason locals before the loop. At the top of each optimizer-step boundary:

    if time.monotonic() - invocation_start >= training_config.max_runtime_minutes * 60:
        latest_checkpoint = save_checkpoint(
            checkpoint_dir / f"step-{state.step:06d}.pt",
            model,
            optimizer,
            scheduler,
            state,
            model_config,
            training_config,
            tokenizer_sha256,
        )
        stopped_early = True
        stop_reason = "max_runtime_minutes"
        break

Return these fields in TrainingResult. Do not write a fake optimizer-step metrics row. A resume must append at state.step + 1 with unchanged token and scheduler continuity.

- [ ] **Step 7: Load and validate the optional validation shard in train.py**

Factor a local helper:

    def load_dataset(
        manifest_path: Path,
        *,
        expected_split: str,
        tokenizer_sha256: str,
        context_length: int,
    ) -> TokenWindowDataset:
        manifest = load_token_shard_manifest(manifest_path)
        if manifest.split != expected_split:
            raise ValueError(
                f"expected {expected_split} manifest, observed {manifest.split}"
            )
        if manifest.tokenizer_sha256 != tokenizer_sha256:
            raise ValueError(f"{expected_split} tokenizer SHA-256 mismatch")
        return TokenWindowDataset(manifest, context_length=context_length)

Load config.train_manifest and config.validation_manifest only. Pass config.validation_batches into train_steps. Add stopped_early and stop_reason to the printed JSON. Never stat, hash, or open config.test_manifest in scripts/train.py.

- [ ] **Step 8: Verify old checkpoints and new behavior, then commit**

Run:

    uv run pytest tests/test_config.py tests/test_overfit.py tests/test_checkpoint_resume.py tests/test_checkpoint_inference.py tests/test_inference.py tests/test_cli.py -q
    uv run python scripts/generate.py --config configs/smoke.yaml --device cpu --checkpoint outputs/m1-smoke/run/checkpoints/step-000040.pt --prompt Jay-LLM --max-new-tokens 2
    uv run ruff check src/jay_llm/config.py src/jay_llm/train.py scripts/train.py

Expected: all tests pass and the existing M1 checkpoint still loads.

Commit:

    git add src/jay_llm/config.py src/jay_llm/train.py scripts/train.py tests/test_config.py tests/test_overfit.py tests/test_cli.py
    git commit -m "feat: add bounded validation training"

---

### Task 7: Frozen 7M Configuration, Prompts, and Full-Shape MPS Probe

**Files:**

- Create: configs/m2-pilot-7m.yaml
- Create: configs/m2-prompts.json
- Modify: scripts/check_mps.py
- Modify: tests/test_config.py
- Modify: tests/test_model.py
- Modify: tests/test_cli.py

**Interfaces:**

- Produces a 24K-vocabulary model with exactly 6,952,192 trainable parameters.
- Produces five fixed, non-training completion prompts.
- Extends scripts/check_mps.py with --full-shape and --optimizer-steps 1..10.
- The probe reports actual batch size, context length, accumulation count, optimizer steps, tokens processed, elapsed seconds, tokens/second, loss, parameter count, and finite gradients.

- [ ] **Step 1: Add failing M2 config and parameter-count tests**

Append:

    def test_m2_pilot_config_is_bounded_and_has_validation_paths() -> None:
        config = load_experiment_config(PROJECT_ROOT / "configs/m2-pilot-7m.yaml")

        assert config.model == ModelConfig(
            vocab_size=24_000,
            context_length=128,
            embedding_dim=128,
            num_layers=4,
            num_heads=4,
            ffn_hidden_dim=512,
            dropout=0.1,
            qkv_bias=False,
            tie_input_output_embeddings=False,
        )
        assert config.training.micro_batch_size == 8
        assert config.training.gradient_accumulation_steps == 4
        assert config.training.max_steps == 256
        assert config.training.max_runtime_minutes == 20.0
        assert config.validation_batches == 16
        assert config.validation_manifest.name == "validation.manifest.json"
        assert config.test_manifest.name == "test.manifest.json"


    def test_m2_model_parameter_count_is_exact() -> None:
        config = load_experiment_config(PROJECT_ROOT / "configs/m2-pilot-7m.yaml")

        assert count_parameters(GPTModel(config.model)) == 6_952_192

Append this subprocess test:

    def test_check_mps_rejects_probe_above_ten_before_device_selection() -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts/check_mps.py"),
                "--config",
                str(PROJECT_ROOT / "configs/smoke.yaml"),
                "--optimizer-steps",
                "11",
            ],
            text=True,
            capture_output=True,
            cwd=PROJECT_ROOT,
            check=False,
        )

        assert result.returncode != 0
        assert "in [1, 10]" in result.stderr

- [ ] **Step 2: Run config/model tests and verify RED**

Run:

    uv run pytest tests/test_config.py tests/test_model.py tests/test_cli.py -q

Expected: the M2 config is absent and check_mps.py does not accept the probe arguments.

- [ ] **Step 3: Add the exact M2 experiment configuration**

Create:

    schema_version: 1
    model:
      vocab_size: 24000
      context_length: 128
      embedding_dim: 128
      num_layers: 4
      num_heads: 4
      ffn_hidden_dim: 512
      dropout: 0.1
      qkv_bias: false
      tie_input_output_embeddings: false
    training:
      learning_rate: 0.0005
      min_lr_ratio: 0.1
      warmup_ratio: 0.02
      weight_decay: 0.1
      betas: [0.9, 0.95]
      gradient_clip_norm: 1.0
      micro_batch_size: 8
      gradient_accumulation_steps: 4
      max_steps: 256
      max_runtime_minutes: 20.0
      seed: 123
      checkpoint_interval: 64
    paths:
      tokenizer_dir: outputs/m2-pilot/tokenizer
      train_manifest: outputs/m2-pilot/data/train.manifest.json
      validation_manifest: outputs/m2-pilot/data/validation.manifest.json
      test_manifest: outputs/m2-pilot/data/test.manifest.json
      output_dir: outputs/m2-pilot/run
    evaluation:
      validation_batches: 16
    prompt: "人工智能的发展"

Create configs/m2-prompts.json as this exact JSON array:

    [
      "人工智能的发展",
      "中国历史上",
      "科学研究表明",
      "在日常生活中",
      "Jay-LLM 是"
    ]

- [ ] **Step 4: Extend check_mps.py to exercise real optimizer memory**

Validate steps with:

    def probe_steps(value: str) -> int:
        parsed = int(value)
        if not 1 <= parsed <= 10:
            raise argparse.ArgumentTypeError("optimizer steps must be in [1, 10]")
        return parsed

When --full-shape is absent, retain the existing batch 2, sequence min(8, context), one micro-batch behavior. When present, use config.training.micro_batch_size, full context_length, and gradient_accumulation_steps. Build AdamW and execute:

    started = time.monotonic()
    tokens_processed = 0
    for _ in range(args.optimizer_steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation_steps):
            inputs = torch.randint(
                0,
                config.model.vocab_size,
                (batch_size, sequence_length),
                dtype=torch.long,
                device=device,
            )
            targets = torch.randint(
                1,
                config.model.vocab_size,
                (batch_size, sequence_length),
                dtype=torch.long,
                device=device,
            )
            loss = language_model_loss(model(inputs), targets, ignore_index=0)
            (loss / accumulation_steps).backward()
            tokens_processed += inputs.numel()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.training.gradient_clip_norm,
        )
        optimizer.step()
    elapsed = time.monotonic() - started

Reject nonfinite loss, gradients, or gradient norm. Print tokens_per_second as tokens_processed / elapsed. Do not save a checkpoint or metric file.

- [ ] **Step 5: Verify GREEN and commit**

Run:

    uv run pytest tests/test_config.py tests/test_model.py tests/test_cli.py -q
    uv run python scripts/check_mps.py --config configs/smoke.yaml
    uv run ruff check configs scripts/check_mps.py tests/test_config.py tests/test_model.py tests/test_cli.py

Expected: tests pass and the existing short MPS probe remains compatible.

Commit:

    git add configs/m2-pilot-7m.yaml configs/m2-prompts.json scripts/check_mps.py tests/test_config.py tests/test_model.py tests/test_cli.py
    git commit -m "feat: freeze M2 pilot configuration"

---

### Task 8: Real Corpus Build and Bounded MPS Pilot

**Files:**

- Runtime-only ignored outputs under outputs/m2-pilot/
- No tracked source changes until Task 9 report writing

**Interfaces:**

- Consumes all code/configuration from Tasks 1–7 and the seven verified raw files.
- Produces ignored source-verification JSON, corpus JSONL/manifests, tokenizer, three uint16 shards, metrics, checkpoints, and generation evidence.

- [ ] **Step 1: Establish a fresh pre-data verification baseline**

Run:

    uv run pytest -q
    uv run ruff check .
    uv run python -m compileall -q src scripts tests
    git status --short

Expected: all tests pass, lint and compile exit zero, and the tracked worktree is clean.

- [ ] **Step 2: Verify all manually downloaded files offline**

Run:

    uv run python scripts/verify_sources.py --catalog configs/m2-sources.yaml --output outputs/m2-pilot/manifests/source-verification.json

Expected:

- exactly seven sources;
- total_bytes 263986609;
- Wikipedia SHA-256 9eb2b04d0a075d024e6bbebd7d2ea1e9afff0f0d8400cdffd19ca58433098b1c;
- no network call and no source mutation.

- [ ] **Step 3: Prepare the real normalized corpus**

Run:

    uv run python scripts/prepare_corpus.py --catalog configs/m2-sources.yaml --output outputs/m2-pilot/corpus --wikipedia-character-cap 12000000

Inspect outputs/m2-pilot/corpus/corpus.manifest.json and enforce all of these gates before tokenizer training:

- every split document count is positive;
- accepted Wikipedia characters are at most 12,000,000;
- Gutenberg characters are between 15% and 25% of accepted characters;
- exact_duplicate and filtering counts are reported;
- every JSONL byte count and SHA-256 matches the file;
- total accepted characters exceed 10,000,000.

If a gate fails, stop before tokenizer training and fix only the relevant extraction/filter rule under its task's tests.

- [ ] **Step 4: Train the formal tokenizer from train.jsonl only**

Run:

    uv run python scripts/train_tokenizer.py --input outputs/m2-pilot/corpus/train.jsonl --input-format jsonl --expected-split train --output outputs/m2-pilot/tokenizer --vocab-size 24000

Verify metadata.json reports vocab_size 24000, special IDs pad=0/unk=1/bos=2/eos=3, unk_count 0, positive token_count, and a 64-character tokenizer SHA-256.

- [ ] **Step 5: Pretokenize train, validation, and test independently**

Run:

    uv run python scripts/pretokenize.py --input outputs/m2-pilot/corpus/train.jsonl --input-format jsonl --expected-split train --tokenizer outputs/m2-pilot/tokenizer/tokenizer.json --output outputs/m2-pilot/data/train.bin --split train --min-length 200

    uv run python scripts/pretokenize.py --input outputs/m2-pilot/corpus/validation.jsonl --input-format jsonl --expected-split validation --tokenizer outputs/m2-pilot/tokenizer/tokenizer.json --output outputs/m2-pilot/data/validation.bin --split validation --min-length 200

    uv run python scripts/pretokenize.py --input outputs/m2-pilot/corpus/test.jsonl --input-format jsonl --expected-split test --tokenizer outputs/m2-pilot/tokenizer/tokenizer.json --output outputs/m2-pilot/data/test.bin --split test --min-length 200

Do not construct a TokenWindowDataset from test.manifest.json before the final post-training loss command.

- [ ] **Step 6: Save and sample the deterministic random baseline**

Create a complete step-0 checkpoint without a training update:

    uv run python - <<'PY'
    import hashlib
    from pathlib import Path

    from jay_llm.checkpoint import TrainState, save_checkpoint
    from jay_llm.config import load_experiment_config
    from jay_llm.model import GPTModel
    from jay_llm.train import build_optimizer_and_scheduler, seed_everything

    config = load_experiment_config(Path("configs/m2-pilot-7m.yaml"))
    tokenizer_path = config.tokenizer_dir / "tokenizer.json"
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    seed_everything(config.training.seed)
    model = GPTModel(config.model)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config.training)
    save_checkpoint(
        Path("outputs/m2-pilot/baseline/step-000000.pt"),
        model,
        optimizer,
        scheduler,
        TrainState(),
        config.model,
        config.training,
        tokenizer_sha256,
    )
    PY

Generate every fixed prompt greedily:

    prompts=("人工智能的发展" "中国历史上" "科学研究表明" "在日常生活中" "Jay-LLM 是")
    for prompt in "${prompts[@]}"; do
      uv run python scripts/generate.py --config configs/m2-pilot-7m.yaml --device mps --checkpoint outputs/m2-pilot/baseline/step-000000.pt --prompt "$prompt" --max-new-tokens 32
    done

Capture stdout as the step-0 comparison evidence. Do not treat random text as a quality failure.

- [ ] **Step 7: Run a two-step full-shape MPS probe and calculate the safe target**

Run:

    uv run python scripts/check_mps.py --config configs/m2-pilot-7m.yaml --full-shape --optimizer-steps 2 | tee outputs/m2-pilot/probe.json

Calculate and print the numeric target from the recorded JSON:

    m2_target_steps=$(uv run python -c 'import json, math; d=json.load(open("outputs/m2-pilot/probe.json", encoding="utf-8")); t=float(d["tokens_per_second"]); print(min(256, math.floor((t * 900 / 4096) / 64) * 64))')
    echo "$m2_target_steps"
    if (( m2_target_steps < 128 )); then
      echo "M2 probe is too slow for a bounded resume pilot" >&2
      exit 1
    fi

Proceed only when the command exits zero, loss/gradients are finite, and MPS does not OOM. The formula keeps projected optimizer compute within 15 minutes and leaves five minutes for validation/checkpoint overhead.

- [ ] **Step 8: Train 64 steps, exit, and resume to the safe target**

First process:

    /usr/bin/time -p uv run python scripts/train.py --config configs/m2-pilot-7m.yaml --device mps --max-steps 64

Check that step-000064.pt exists and the final row reports exactly 262,144 tokens.

Recalculate the target from both the probe and the first segment's observed throughput:

    m2_target_steps=$(uv run python -c 'import json, math; probe=json.load(open("outputs/m2-pilot/probe.json", encoding="utf-8")); rows=[json.loads(line) for line in open("outputs/m2-pilot/run/metrics.jsonl", encoding="utf-8")]; t=min(float(probe["tokens_per_second"]), float(rows[-1]["tokens_per_second"])); by_fifteen=math.floor((t*900/4096)/64)*64; print(min(256, by_fifteen))')
    echo "$m2_target_steps"
    if (( m2_target_steps < 128 )); then
      echo "Observed training speed cannot complete a bounded resume pilot" >&2
      exit 1
    fi

Second process in the same shell:

    /usr/bin/time -p uv run python scripts/train.py --config configs/m2-pilot-7m.yaml --device mps --resume outputs/m2-pilot/run/checkpoints/step-000064.pt --max-steps "$m2_target_steps"

Confirm that the numeric target is at most 256, metrics append at step 65, tokens advance from 262,144 to 266,240, and validation loss/perplexity appear at checkpoint steps.

- [ ] **Step 9: Evaluate test loss exactly once**

After training is complete, run:

    uv run python - <<'PY'
    import hashlib
    import json
    from pathlib import Path

    from jay_llm.checkpoint import load_inference_checkpoint
    from jay_llm.config import load_experiment_config
    from jay_llm.data import TokenWindowDataset, load_token_shard_manifest
    from jay_llm.device import select_device
    from jay_llm.model import GPTModel
    from jay_llm.train import evaluate_loss

    config = load_experiment_config(Path("configs/m2-pilot-7m.yaml"))
    device = select_device("mps")
    tokenizer_path = config.tokenizer_dir / "tokenizer.json"
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    checkpoint = sorted((config.output_dir / "checkpoints").glob("step-*.pt"))[-1]
    model = GPTModel(config.model).to(device)
    state = load_inference_checkpoint(
        checkpoint,
        model,
        config.model,
        config.training,
        tokenizer_sha256,
        map_location=device,
    )
    manifest = load_token_shard_manifest(config.test_manifest)
    if manifest.split != "test" or manifest.tokenizer_sha256 != tokenizer_sha256:
        raise ValueError("test manifest identity mismatch")
    dataset = TokenWindowDataset(manifest, context_length=config.model.context_length)
    loss = evaluate_loss(
        model,
        dataset,
        micro_batch_size=config.training.micro_batch_size,
        micro_batch_index=0,
        device=device,
        num_batches=config.validation_batches,
    )
    print(json.dumps({"checkpoint": str(checkpoint), "step": state.step, "test_loss": loss}))
    PY

This is the first command allowed to instantiate a dataset from test.manifest.json.

- [ ] **Step 10: Generate final fixed-prompt evidence**

Resolve and use the final numeric checkpoint filename:

    m2_final_checkpoint=$(find outputs/m2-pilot/run/checkpoints -maxdepth 1 -type f -name 'step-*.pt' | sort | tail -n 1)
    test -f "$m2_final_checkpoint"
    prompts=("人工智能的发展" "中国历史上" "科学研究表明" "在日常生活中" "Jay-LLM 是")
    for prompt in "${prompts[@]}"; do
      uv run python scripts/generate.py --config configs/m2-pilot-7m.yaml --device mps --checkpoint "$m2_final_checkpoint" --prompt "$prompt" --max-new-tokens 32
    done

Compare against step 0 for valid decoding, replacement characters, immediate loops, and diversity; do not describe subjective fluency as a benchmark score.

---

### Task 9: UI Verification, Report, and Final Audit

**Files:**

- Create: docs/m2-pilot-report.md
- Modify: README.md
- Modify: docs/data-policy.md

**Interfaces:**

- Documents the exact measured M2 artifacts and commands.
- Leaves the default Chainlit smoke checkpoint unchanged.
- Provides an opt-in M2 UI command through existing environment variables.

- [ ] **Step 1: Write the source and data-policy record**

Extend docs/data-policy.md with the seven source IDs, download and resolved URLs, catalog copyright flags, licenses, actual SHA-256 values from configs/m2-sources.yaml, acquisition date 2026-07-30, the 300,000,000-byte gate, transformations NFKC/OpenCC t2s/markup removal/exact deduplication, and the rule that raw/processed corpora are local ignored artifacts.

State that Wikimedia attribution is retained through title, revision ID, stable oldid URL, and CC BY-SA 4.0/GFDL metadata. State that Gutenberg headers are excluded from model input while the immutable raw files and source records remain local.

- [ ] **Step 2: Write the measured M2 report without placeholders**

Create docs/m2-pilot-report.md only after Task 8. Copy exact values from:

- outputs/m2-pilot/manifests/source-verification.json;
- outputs/m2-pilot/corpus/corpus.manifest.json;
- outputs/m2-pilot/tokenizer/metadata.json;
- the three shard manifests;
- outputs/m2-pilot/run/metrics.jsonl;
- the test-loss stdout;
- step-0 and final generation stdout;
- /usr/bin/time output.

The report headings are Sources and licenses, Cleaning and splits, Tokenizer, Model and resource probe, Training and resume, Validation/test loss, Generation comparison, UI check, Limitations, and Reference-repository audit. Every claim must contain a measured value or an explicit limitation; do not infer chat ability.

- [ ] **Step 3: Document the reproducible workflow**

Update README.md with offline source verification, corpus preparation, train-only tokenizer, three shard commands, the MPS probe, two-process training/resume, generation, and this M2 UI launch:

    m2_final_checkpoint=$(find outputs/m2-pilot/run/checkpoints -maxdepth 1 -type f -name 'step-*.pt' | sort | tail -n 1)
    JAY_LLM_CONFIG=configs/m2-pilot-7m.yaml \
    JAY_LLM_CHECKPOINT="$m2_final_checkpoint" \
    JAY_LLM_DEVICE=mps \
    JAY_LLM_MAX_NEW_TOKENS=32 \
    uv run --group ui chainlit run scripts/chat_app.py --host 127.0.0.1 --port 8000 --headless

The prose immediately below the command must state the exact final checkpoint filename measured in Task 8. Keep the M1.5 command and label the M2 interface as local text completion, not chat.

- [ ] **Step 4: Run the M2 checkpoint in the local interface**

The checked-in Chainlit origin allowlist permits port 8000 only. Inspect the listener before changing it:

    lsof -nP -iTCP:8000 -sTCP:LISTEN

If port 8000 is owned by this project's chainlit run scripts/chat_app.py process, record its exact command and stop it gracefully with Ctrl+C in its owning terminal. If it belongs to any other command or working directory, do not signal it; report the UI verification as blocked and leave the process untouched.

Start the M2 QA instance on port 8000:

    m2_final_checkpoint=$(find outputs/m2-pilot/run/checkpoints -maxdepth 1 -type f -name 'step-*.pt' | sort | tail -n 1)
    test -f "$m2_final_checkpoint"
    JAY_LLM_CONFIG=configs/m2-pilot-7m.yaml \
    JAY_LLM_CHECKPOINT="$m2_final_checkpoint" \
    JAY_LLM_DEVICE=mps \
    JAY_LLM_MAX_NEW_TOKENS=32 \
    uv run --group ui chainlit run scripts/chat_app.py --host 127.0.0.1 --port 8000 --headless

Use browser automation to open http://127.0.0.1:8000, submit 人工智能的发展, confirm streamed nonempty Unicode output, confirm the displayed model step matches the final checkpoint, capture one screenshot under output/playwright/, then stop the M2 service. If an M1 service was running before the check, restart its recorded command with the original smoke environment and verify port 8000 responds again.

- [ ] **Step 5: Run full verification**

Run:

    uv run pytest -q
    uv run ruff check .
    uv run python -m compileall -q src scripts tests
    git diff --check
    du -sh data/raw/m2 outputs/m2-pilot .venv
    find data outputs -type f -size +1G -print

Expected: all tests pass, lint/compile/diff checks pass, no individual data/output file exceeds 1 GiB, and every training invocation recorded less than 20 minutes.

- [ ] **Step 6: Audit the reference checkout**

Run:

    git -C /Users/jay/.codex/visualizations/2026/07/22/019f88a4-e30a-7172-af87-7bd2248bd7e2/work/LLMs-from-scratch rev-parse HEAD
    git -C /Users/jay/.codex/visualizations/2026/07/22/019f88a4-e30a-7172-af87-7bd2248bd7e2/work/LLMs-from-scratch status --short
    git -C /Users/jay/.codex/visualizations/2026/07/22/019f88a4-e30a-7172-af87-7bd2248bd7e2/work/LLMs-from-scratch diff --quiet

Expected HEAD is f77106d3c66dc249e6b16e4b056534b4ca1820e6, status output is empty, and diff exits zero.

- [ ] **Step 7: Commit documentation and evidence**

Run:

    git add README.md docs/data-policy.md docs/m2-pilot-report.md
    git commit -m "docs: record M2 pilot evidence"
    git status --short --branch

Expected: the final tracked worktree is clean; ignored corpus/checkpoint artifacts remain local.
