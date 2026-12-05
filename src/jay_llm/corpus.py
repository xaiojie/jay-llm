"""Streaming extraction and normalization for offline M2 Chinese corpora."""

from __future__ import annotations

import bz2
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote
from xml.etree import ElementTree

import mwparserfromhell
from opencc import OpenCC

from jay_llm.data import SplitName, split_name
from jay_llm.sources import VerifiedSource

_REMOVED_WIKI_TAGS = frozenset(
    {
        "gallery",
        "math",
        "ref",
        "references",
        "score",
        "source",
        "syntaxhighlight",
        "table",
        "timeline",
    }
)
_REMOVED_LINK_PREFIXES = (
    "category:",
    "分类:",
    "分類:",
    "file:",
    "文件:",
    "檔案:",
    "image:",
    "图像:",
    "圖像:",
    "图片:",
    "圖片:",
    "media:",
    "媒体:",
    "媒體:",
)
_MAGIC_WORD_RE = re.compile(r"__[A-Z]+__")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\u3000]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]")
_GUTENBERG_HEADING_RE = re.compile(
    r"^第[〇零一二三四五六七八九十百千两兩\d]+[回卷篇章][^\n]*$",
    re.MULTILINE,
)
_SPLITS: tuple[SplitName, ...] = ("train", "validation", "test")
_MIN_DOCUMENT_CHARACTERS = 200
_CORPUS_RECORD_KEYS = frozenset(
    {
        "document_id",
        "source_id",
        "title",
        "revision_or_ebook_id",
        "source_url",
        "license",
        "split",
        "text_sha256",
        "character_count",
        "text",
    }
)


@dataclass(frozen=True, slots=True)
class RawDocument:
    """One extracted document with source provenance before split normalization."""

    document_id: str
    source_id: str
    title: str
    revision_or_ebook_id: str
    source_url: str
    license: str
    text: str


@lru_cache(maxsize=1)
def _t2s_converter() -> OpenCC:
    return OpenCC("t2s")


def _collapse_whitespace(value: str) -> str:
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    return _EXCESS_NEWLINES_RE.sub("\n\n", joined).strip()


def normalize_training_text(value: str) -> str:
    """Apply NFKC, OpenCC t2s conversion, and whitespace cleanup."""

    nfkc = unicodedata.normalize("NFKC", value)
    simplified = _t2s_converter().convert(nfkc)
    return _collapse_whitespace(simplified)


def _safe_remove(wikicode: mwparserfromhell.wikicode.Wikicode, node: object) -> None:
    try:
        wikicode.remove(node)
    except ValueError:
        return


def clean_wikitext(value: str) -> str:
    """Strip MediaWiki templates, tables, refs, comments, and non-prose links."""

    if not value:
        return ""
    wikicode = mwparserfromhell.parse(value)

    for comment in list(wikicode.filter_comments(recursive=True)):
        _safe_remove(wikicode, comment)

    for tag in list(wikicode.filter_tags(recursive=True)):
        if str(tag.tag).strip().lower() in _REMOVED_WIKI_TAGS:
            _safe_remove(wikicode, tag)

    for template in list(wikicode.filter_templates(recursive=True)):
        _safe_remove(wikicode, template)

    for link in list(wikicode.filter_wikilinks(recursive=True)):
        title = str(link.title).strip().lower()
        if title.startswith(_REMOVED_LINK_PREFIXES):
            _safe_remove(wikicode, link)

    stripped = wikicode.strip_code(normalize=True, collapse=True)
    cleaned = _MAGIC_WORD_RE.sub("", stripped)
    return _collapse_whitespace(cleaned)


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
    """Stream namespace-0 non-redirect articles from a bzip2 Wikipedia XML dump."""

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
                try:
                    cleaned = clean_wikitext(wikitext)
                except Exception:
                    cleaned = ""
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
                    text=cleaned,
                )
            element.clear()


def extract_gutenberg_body(value: str, title: str) -> str:
    """Slice work prose between the exact Project Gutenberg START and END markers."""

    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    start_marker = f"*** START OF THE PROJECT GUTENBERG EBOOK {title} ***"
    end_marker = f"*** END OF THE PROJECT GUTENBERG EBOOK {title} ***"

    start_count = normalized.count(start_marker)
    if start_count != 1:
        raise ValueError(f"Gutenberg START marker mismatch for {title}: count={start_count}")

    end_count = normalized.count(end_marker)
    if end_count != 1:
        raise ValueError(f"Gutenberg END marker mismatch for {title}: count={end_count}")

    start_index = normalized.index(start_marker)
    end_index = normalized.index(end_marker)
    if start_index >= end_index:
        raise ValueError(f"Gutenberg START/END markers are reversed for {title}")

    body_start = normalized.find("\n", start_index)
    if body_start == -1 or body_start >= end_index:
        return ""
    return normalized[body_start + 1 : end_index].strip()


def _split_oversized_unit(unit: str, max_chunk_characters: int) -> list[str]:
    if len(unit) <= max_chunk_characters:
        return [unit]
    if "\n" in unit:
        chunks: list[str] = []
        current_lines: list[str] = []
        current_len = 0
        for line in unit.split("\n"):
            if len(line) > max_chunk_characters:
                if current_lines:
                    chunks.append("\n".join(current_lines))
                    current_lines = []
                    current_len = 0
                for start in range(0, len(line), max_chunk_characters):
                    chunks.append(line[start : start + max_chunk_characters])
                continue
            extra = len(line) + (1 if current_lines else 0)
            if current_lines and current_len + extra > max_chunk_characters:
                chunks.append("\n".join(current_lines))
                current_lines = [line]
                current_len = len(line)
            else:
                current_lines.append(line)
                current_len += extra
        if current_lines:
            chunks.append("\n".join(current_lines))
        return chunks
    return [
        unit[start : start + max_chunk_characters]
        for start in range(0, len(unit), max_chunk_characters)
    ]


def _chunk_chapter(chapter_text: str, max_chunk_characters: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", chapter_text) if part.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        units.extend(_split_oversized_unit(paragraph, max_chunk_characters))

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        extra = len(unit) + (2 if current else 0)
        if current and current_len + extra > max_chunk_characters:
            chunks.append("\n\n".join(current))
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len += extra
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _split_gutenberg_chapters(body: str, book_title: str) -> list[tuple[str, str]]:
    matches = list(_GUTENBERG_HEADING_RE.finditer(body))
    if not matches:
        return [(book_title, body)] if body.strip() else []

    chapters: list[tuple[str, str]] = []
    preamble = body[: matches[0].start()].strip()
    if preamble:
        chapters.append((book_title, preamble))

    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        chapter_text = body[start:end].strip()
        if not chapter_text:
            continue
        heading = match.group(0).strip()
        chapters.append((f"{book_title} - {heading}", chapter_text))
    return chapters


def iter_gutenberg_documents(
    source: VerifiedSource,
    max_chunk_characters: int = 8_000,
) -> Iterator[RawDocument]:
    """Extract chapter-bounded public-domain chunks from one verified Gutenberg file."""

    if source.spec.ebook_id is None or source.spec.title is None:
        raise ValueError(f"Gutenberg source lacks ebook_id or title: {source.spec.source_id}")
    if max_chunk_characters <= 0:
        raise ValueError("max_chunk_characters must be positive")

    raw_text = source.spec.path.read_bytes().decode("utf-8", errors="strict")
    body = extract_gutenberg_body(raw_text, source.spec.title)
    chapters = _split_gutenberg_chapters(body, source.spec.title)
    source_url = f"https://www.gutenberg.org/ebooks/{source.spec.ebook_id}"

    for chapter_index, (chapter_title, chapter_text) in enumerate(chapters, start=1):
        for chunk_index, chunk in enumerate(
            _chunk_chapter(chapter_text, max_chunk_characters),
            start=1,
        ):
            yield RawDocument(
                document_id=(
                    f"gutenberg:{source.spec.ebook_id}:chapter:{chapter_index}:chunk:{chunk_index}"
                ),
                source_id=source.spec.source_id,
                title=chapter_title,
                revision_or_ebook_id=str(source.spec.ebook_id),
                source_url=source_url,
                license=source.spec.license,
                text=chunk,
            )


@dataclass(frozen=True, slots=True)
class CorpusRecord:
    """One normalized, provenance-rich JSONL record assigned to a corpus split."""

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
    """Measured counts, reject statistics, and file digests for prepared splits."""

    schema_version: int
    document_count: int
    character_count: int
    split_document_counts: dict[str, int]
    split_character_counts: dict[str, int]
    source_document_counts: dict[str, int]
    source_character_counts: dict[str, int]
    rejected_by_reason: dict[str, int]
    files: dict[str, dict[str, str | int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prepare_record(document: RawDocument) -> CorpusRecord | None:
    text = normalize_training_text(document.text)
    if len(text) < _MIN_DOCUMENT_CHARACTERS:
        return None
    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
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
    handle.write(json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_document_streams(
    literature: Iterable[RawDocument],
    wikipedia: Iterable[RawDocument],
    output_dir: Path,
    *,
    wikipedia_character_cap: int = 12_000_000,
) -> CorpusManifest:
    """Normalize, hash-deduplicate, split, and atomically persist M2 JSONL streams."""

    if wikipedia_character_cap < 0:
        raise ValueError("wikipedia_character_cap must be non-negative")

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    handles: dict[SplitName, TextIO] = {}
    temp_paths: dict[SplitName, Path] = {}
    split_document_counts: dict[str, int] = {split: 0 for split in _SPLITS}
    split_character_counts: dict[str, int] = {split: 0 for split in _SPLITS}
    source_document_counts: dict[str, int] = {}
    source_character_counts: dict[str, int] = {}
    rejected_by_reason: dict[str, int] = {
        "empty_or_short": 0,
        "exact_duplicate": 0,
        "extraction_empty": 0,
        "wikipedia_character_cap": 0,
    }
    seen_hashes: set[bytes] = set()
    literature_accepted_characters = 0
    wikipedia_accepted_characters = 0

    def accept(record: CorpusRecord) -> None:
        _write_record(handles[record.split], record)
        split_document_counts[record.split] += 1
        split_character_counts[record.split] += record.character_count
        source_document_counts[record.source_id] = (
            source_document_counts.get(record.source_id, 0) + 1
        )
        source_character_counts[record.source_id] = (
            source_character_counts.get(record.source_id, 0) + record.character_count
        )

    try:
        with ExitStack() as stack:
            for split in _SPLITS:
                temporary = stack.enter_context(
                    tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        dir=destination,
                        delete=False,
                    )
                )
                handles[split] = temporary
                temp_paths[split] = Path(temporary.name)

            for document in literature:
                if not document.text.strip():
                    rejected_by_reason["extraction_empty"] += 1
                    continue
                record = _prepare_record(document)
                if record is None:
                    rejected_by_reason["empty_or_short"] += 1
                    continue
                digest_bytes = bytes.fromhex(record.text_sha256)
                if digest_bytes in seen_hashes:
                    rejected_by_reason["exact_duplicate"] += 1
                    continue
                seen_hashes.add(digest_bytes)
                accept(record)
                literature_accepted_characters += record.character_count

            effective_wiki_cap = min(wikipedia_character_cap, literature_accepted_characters * 4)
            for document in wikipedia:
                if not document.text.strip():
                    rejected_by_reason["extraction_empty"] += 1
                    continue
                record = _prepare_record(document)
                if record is None:
                    rejected_by_reason["empty_or_short"] += 1
                    continue
                digest_bytes = bytes.fromhex(record.text_sha256)
                if digest_bytes in seen_hashes:
                    rejected_by_reason["exact_duplicate"] += 1
                    continue
                if wikipedia_accepted_characters + record.character_count > effective_wiki_cap:
                    rejected_by_reason["wikipedia_character_cap"] += 1
                    break
                seen_hashes.add(digest_bytes)
                accept(record)
                wikipedia_accepted_characters += record.character_count

            empty_splits = [split for split in _SPLITS if split_document_counts[split] == 0]
            if empty_splits:
                raise ValueError(f"corpus split cannot be empty: {empty_splits}")

            for handle in handles.values():
                handle.flush()
                os.fsync(handle.fileno())

        for split in _SPLITS:
            os.replace(temp_paths[split], destination / f"{split}.jsonl")
        temp_paths.clear()
    except BaseException:
        for temp_path in temp_paths.values():
            temp_path.unlink(missing_ok=True)
        raise

    files: dict[str, dict[str, str | int]] = {}
    for split in _SPLITS:
        file_path = destination / f"{split}.jsonl"
        files[split] = {
            "file": file_path.name,
            "sha256": _sha256_file(file_path),
            "byte_count": file_path.stat().st_size,
        }

    manifest = CorpusManifest(
        schema_version=1,
        document_count=sum(split_document_counts.values()),
        character_count=sum(split_character_counts.values()),
        split_document_counts=split_document_counts,
        split_character_counts=split_character_counts,
        source_document_counts=dict(sorted(source_document_counts.items())),
        source_character_counts=dict(sorted(source_character_counts.items())),
        rejected_by_reason=rejected_by_reason,
        files=files,
    )

    manifest_path = destination / "corpus.manifest.json"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination,
        delete=False,
    ) as temp_manifest:
        temp_manifest_path = Path(temp_manifest.name)
        try:
            json.dump(
                manifest.to_dict(),
                temp_manifest,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            temp_manifest.write("\n")
            temp_manifest.flush()
            os.fsync(temp_manifest.fileno())
        except BaseException:
            temp_manifest_path.unlink(missing_ok=True)
            raise
    os.replace(temp_manifest_path, manifest_path)
    return manifest


def prepare_corpus(
    verified_sources: Sequence[VerifiedSource],
    output_dir: Path,
    *,
    wikipedia_character_cap: int = 12_000_000,
) -> CorpusManifest:
    """Stream verified Gutenberg and Wikipedia sources into deterministic split JSONL files."""

    gutenberg_sources = [s for s in verified_sources if s.spec.kind == "gutenberg_text"]
    wiki_sources = [s for s in verified_sources if s.spec.kind == "wikimedia_xml_bz2"]

    def literature_stream() -> Iterator[RawDocument]:
        for source in gutenberg_sources:
            yield from iter_gutenberg_documents(source)

    def wikipedia_stream() -> Iterator[RawDocument]:
        for source in wiki_sources:
            yield from iter_wikipedia_documents(source)

    return prepare_document_streams(
        literature_stream(),
        wikipedia_stream(),
        output_dir,
        wikipedia_character_cap=wikipedia_character_cap,
    )


def iter_corpus_records(
    path: Path,
    expected_split: SplitName | None = None,
) -> Iterator[CorpusRecord]:
    """Stream and validate provenance-rich CorpusRecord lines from a JSONL file."""

    if expected_split is not None and expected_split not in _SPLITS:
        raise ValueError(f"invalid expected_split: {expected_split}")

    source_path = Path(path)
    with source_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                raise ValueError(f"blank line at {source_path}:{line_number}")
            try:
                payload = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(f"malformed JSON at {source_path}:{line_number}") from error
            if not isinstance(payload, dict):
                raise ValueError(f"JSONL record must be an object at {source_path}:{line_number}")
            if set(payload) != _CORPUS_RECORD_KEYS:
                raise ValueError(
                    f"JSONL record keys mismatch at {source_path}:{line_number}: "
                    f"missing={sorted(_CORPUS_RECORD_KEYS - set(payload))}, "
                    f"extra={sorted(set(payload) - _CORPUS_RECORD_KEYS)}"
                )

            split = payload["split"]
            if split not in _SPLITS:
                raise ValueError(f"invalid split {split!r} at {source_path}:{line_number}")
            if expected_split is not None and split != expected_split:
                raise ValueError(
                    f"split mismatch at {source_path}:{line_number}: "
                    f"expected {expected_split}, observed {split}"
                )

            for field_name in (
                "document_id",
                "source_id",
                "title",
                "revision_or_ebook_id",
                "source_url",
                "license",
                "text_sha256",
                "text",
            ):
                if not isinstance(payload[field_name], str):
                    raise ValueError(
                        f"field {field_name} must be a string at {source_path}:{line_number}"
                    )

            text = payload["text"]
            character_count = payload["character_count"]
            if (
                isinstance(character_count, bool)
                or not isinstance(character_count, int)
                or character_count != len(text)
            ):
                raise ValueError(f"character_count mismatch at {source_path}:{line_number}")

            expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if payload["text_sha256"] != expected_hash:
                raise ValueError(f"text_sha256 mismatch at {source_path}:{line_number}")

            yield CorpusRecord(
                document_id=payload["document_id"],
                source_id=payload["source_id"],
                title=payload["title"],
                revision_or_ebook_id=payload["revision_or_ebook_id"],
                source_url=payload["source_url"],
                license=payload["license"],
                split=split,
                text_sha256=payload["text_sha256"],
                character_count=character_count,
                text=text,
            )
