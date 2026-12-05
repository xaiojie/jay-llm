import bz2
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

import jay_llm.corpus as corpus_module
from jay_llm.corpus import (
    CorpusManifest,
    CorpusRecord,
    RawDocument,
    clean_wikitext,
    extract_gutenberg_body,
    iter_corpus_records,
    iter_gutenberg_documents,
    iter_wikipedia_documents,
    normalize_training_text,
    prepare_document_streams,
)
from jay_llm.data import split_name
from jay_llm.sources import SourceSpec, VerifiedSource


def write_wiki_dump(path: Path) -> None:
    xml = """<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
    <page><title>有效页面</title><ns>0</ns><id>11</id>
    <revision><id>22</id><text>'''标题''' [[人工智能|AI]] {{模板}}
    &lt;ref&gt;来源&lt;/ref&gt; 正文。</text></revision>
    </page>
    <page><title>重定向</title><ns>0</ns><id>12</id><redirect title="有效页面"/>
    <revision><id>23</id><text>#REDIRECT [[有效页面]]</text></revision></page>
    <page><title>讨论:跳过</title><ns>1</ns><id>13</id>
    <revision><id>24</id><text>不应导入</text></revision></page>
    </mediawiki>"""
    path.write_bytes(bz2.compress(xml.encode()))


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


def test_wikipedia_iterator_filters_namespace_and_redirects(tmp_path: Path) -> None:
    path = tmp_path / "wiki.xml.bz2"
    write_wiki_dump(path)

    documents = list(iter_wikipedia_documents(verified_source(path, kind="wikimedia_xml_bz2")))

    assert len(documents) == 1
    assert documents[0].document_id == "zhwiki:22"
    assert "oldid=22" in documents[0].source_url
    assert documents[0].title == "有效页面"


def test_gutenberg_iterator_splits_oversized_unique_chapters(tmp_path: Path) -> None:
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
        list(iter_wikipedia_documents(verified_source(path, kind="wikimedia_xml_bz2")))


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
        raw(id_for_split("train", "book"), "book", "繁體內容" * 80),
        raw("book:duplicate", "book", "繁體內容" * 80),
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

    assert isinstance(manifest, CorpusManifest)
    assert all(isinstance(record, CorpusRecord) for record in records)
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


def test_prepare_streams_caps_wikipedia_to_four_times_literature(tmp_path: Path) -> None:
    literature = [
        raw(id_for_split(split, f"ratio-{split}"), "book", f"文学正文{split}" * 40)
        for split in ("train", "validation", "test")
    ]
    wikipedia = [
        raw(f"wiki-ratio:{index}", "wiki", f"维基百科内容{index}" * 60)
        for index in range(30)
    ]

    manifest = prepare_document_streams(
        literature,
        wikipedia,
        tmp_path,
        wikipedia_character_cap=12_000_000,
    )

    assert manifest.source_character_counts["wiki"] <= manifest.source_character_counts["book"] * 4
    assert manifest.rejected_by_reason["wikipedia_character_cap"] == 1
