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
