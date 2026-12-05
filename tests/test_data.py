import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from jay_llm.corpus import iter_corpus_records
from jay_llm.data import (
    TokenWindowDataset,
    load_token_shard_manifest,
    normalize_document,
    normalize_documents,
    split_name,
    write_token_shard,
)
from jay_llm.tokenizer import SPECIAL_TOKEN_IDS, load_tokenizer, train_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "tests/fixtures/m1_smoke.txt"


@pytest.fixture
def trained_tokenizer(tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer"
    metadata = train_tokenizer([FIXTURE], tokenizer_dir, vocab_size=512)
    tokenizer = load_tokenizer(tokenizer_dir / "tokenizer.json")
    return tokenizer, metadata


def test_normalize_filters_empty_nfkc_and_exact_duplicates() -> None:
    documents = ["  ＡＢＣ  ", "", "ABC", "不同文档", "  "]

    assert normalize_documents(documents) == ["ABC", "不同文档"]


def test_hash_split_is_stable_for_the_same_document() -> None:
    first = split_name("同一篇文档")

    assert first in {"train", "validation", "test"}
    assert split_name("同一篇文档") == first


def test_shard_inserts_eos_between_every_document(tmp_path: Path, trained_tokenizer) -> None:
    tokenizer, metadata = trained_tokenizer
    manifest = write_token_shard(
        ["第一篇文档", "第二篇文档"],
        tokenizer,
        tmp_path / "train.bin",
        split="train",
        tokenizer_sha256=metadata.tokenizer_sha256,
    )

    tokens = np.memmap(manifest.path, mode="r", dtype="<u2")

    assert tokens.tolist().count(SPECIAL_TOKEN_IDS["<|eos|>"]) == 2
    assert manifest.document_count == 2
    assert manifest.byte_count == manifest.token_count * 2


def test_memmap_window_is_shifted_by_one(tmp_path: Path, trained_tokenizer) -> None:
    tokenizer, metadata = trained_tokenizer
    manifest = write_token_shard(
        ["天地玄黄，宇宙洪荒。"],
        tokenizer,
        tmp_path / "train.bin",
        split="train",
        tokenizer_sha256=metadata.tokenizer_sha256,
    )
    dataset = TokenWindowDataset(manifest, context_length=4, stride=4)

    inputs, targets = dataset[0]

    assert inputs.tolist()[1:] == targets.tolist()[:-1]
    assert inputs.dtype == torch.long
    assert targets.dtype == torch.long


def test_manifest_round_trip_validates_shard_size(tmp_path: Path, trained_tokenizer) -> None:
    tokenizer, metadata = trained_tokenizer
    manifest = write_token_shard(
        ["足够长度的测试文档。"],
        tokenizer,
        tmp_path / "train.bin",
        split="train",
        tokenizer_sha256=metadata.tokenizer_sha256,
    )
    loaded = load_token_shard_manifest(manifest.manifest_path)
    assert loaded == manifest

    with manifest.path.open("ab") as handle:
        handle.write(b"\x00\x00")

    with pytest.raises(ValueError, match="byte count"):
        load_token_shard_manifest(manifest.manifest_path)


def test_dataset_rejects_data_shorter_than_context_plus_one(
    tmp_path: Path,
    trained_tokenizer,
) -> None:
    tokenizer, metadata = trained_tokenizer
    manifest = write_token_shard(
        ["短"],
        tokenizer,
        tmp_path / "train.bin",
        split="train",
        tokenizer_sha256=metadata.tokenizer_sha256,
    )

    with pytest.raises(ValueError, match=r"context_length \+ 1"):
        TokenWindowDataset(manifest, context_length=128)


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
