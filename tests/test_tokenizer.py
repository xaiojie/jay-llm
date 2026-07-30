import json
from pathlib import Path

import pytest

from jay_llm.tokenizer import (
    SPECIAL_TOKEN_IDS,
    encode_document,
    load_tokenizer,
    train_tokenizer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "tests/fixtures/m1_smoke.txt"


@pytest.fixture
def tokenizer_dir(tmp_path: Path) -> Path:
    train_tokenizer([FIXTURE], tmp_path, vocab_size=512)
    return tmp_path


def test_tokenizer_round_trips_chinese_english_and_punctuation(tokenizer_dir: Path) -> None:
    tokenizer = load_tokenizer(tokenizer_dir / "tokenizer.json")
    text = "你好，Jay-LLM! Hello, world."

    ids = tokenizer.encode(text, add_special_tokens=False).ids

    assert tokenizer.decode(ids, skip_special_tokens=False) == text


def test_tokenizer_freezes_special_token_ids_and_round_trips_them(
    tokenizer_dir: Path,
) -> None:
    tokenizer = load_tokenizer(tokenizer_dir / "tokenizer.json")
    text = "<|bos|>你好<|eos|>"

    assert {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKEN_IDS} == SPECIAL_TOKEN_IDS
    assert tokenizer.decode(
        tokenizer.encode(text, add_special_tokens=False).ids,
        skip_special_tokens=False,
    ) == text


def test_training_writes_complete_measured_metadata(tmp_path: Path) -> None:
    metadata = train_tokenizer([FIXTURE], tmp_path, vocab_size=512)
    persisted = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))

    assert metadata.special_token_ids == SPECIAL_TOKEN_IDS
    assert metadata.vocab_size == 512
    assert metadata.unk_count == 0
    assert metadata.character_coverage == 1.0
    assert metadata.character_count == len(FIXTURE.read_text(encoding="utf-8"))
    assert metadata.token_count > 0
    assert metadata.compression_ratio > 0
    assert persisted == metadata.to_dict()
    assert len(metadata.tokenizer_sha256) == 64


def test_encode_document_appends_exactly_one_eos(tokenizer_dir: Path) -> None:
    tokenizer = load_tokenizer(tokenizer_dir / "tokenizer.json")

    ids = encode_document(tokenizer, "中文测试")

    assert ids[-1] == SPECIAL_TOKEN_IDS["<|eos|>"]
    assert ids.count(SPECIAL_TOKEN_IDS["<|eos|>"]) == 1
