from pathlib import Path

import numpy as np
import pytest
import torch

from jay_llm.data import (
    TokenWindowDataset,
    load_token_shard_manifest,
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
