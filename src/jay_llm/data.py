"""Deterministic document cleaning and memory-mapped token shards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from jay_llm.tokenizer import SPECIAL_TOKEN_IDS, encode_document

SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True, slots=True)
class TokenShardManifest:
    """Validated metadata for one little-endian uint16 token shard."""

    schema_version: int
    manifest_path: Path
    path: Path
    dtype: str
    endianness: str
    split: SplitName
    token_count: int
    byte_count: int
    document_count: int
    normalized_character_count: int
    source_sha256: str
    tokenizer_sha256: str
    eos_id: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "shard_file": self.path.name,
            "dtype": self.dtype,
            "endianness": self.endianness,
            "split": self.split,
            "token_count": self.token_count,
            "byte_count": self.byte_count,
            "document_count": self.document_count,
            "normalized_character_count": self.normalized_character_count,
            "source_sha256": self.source_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "eos_id": self.eos_id,
        }


def normalize_document(document: str, min_length: int = 1) -> str | None:
    """Strip, NFKC-normalize, and length-filter one document."""

    if min_length <= 0:
        raise ValueError("min_length must be positive")
    text = unicodedata.normalize("NFKC", document).strip()
    return text if len(text) >= min_length else None


def normalize_documents(documents: Iterable[str], min_length: int = 1) -> list[str]:
    """Strip, NFKC-normalize, filter, and exactly deduplicate documents."""

    if min_length <= 0:
        raise ValueError("min_length must be positive")
    normalized: list[str] = []
    observed: set[str] = set()
    for document in documents:
        text = normalize_document(document, min_length=min_length)
        if text is None or text in observed:
            continue
        observed.add(text)
        normalized.append(text)
    return normalized


def split_name(
    document: str,
    train_percent: int = 90,
    validation_percent: int = 5,
) -> SplitName:
    """Assign a document to a stable split using its normalized content hash."""

    if not 0 < train_percent < 100:
        raise ValueError("train_percent must be between 1 and 99")
    if not 0 <= validation_percent < 100:
        raise ValueError("validation_percent must be between 0 and 99")
    if train_percent + validation_percent >= 100:
        raise ValueError("train and validation percentages must leave room for test")
    normalized = unicodedata.normalize("NFKC", document).strip()
    bucket = int.from_bytes(hashlib.sha256(normalized.encode("utf-8")).digest()[:8], "big") % 100
    if bucket < train_percent:
        return "train"
    if bucket < train_percent + validation_percent:
        return "validation"
    return "test"


def read_text_documents(path: Path) -> list[str]:
    """Read an M1 text fixture where blank lines separate documents."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return re.split(r"\n\s*\n", source.read_text(encoding="utf-8"))


def _documents_sha256(documents: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_sha256(value: str, label: str) -> None:
    if len(value) != 64:
        raise ValueError(f"{label} must be a 64-character SHA-256")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{label} must be hexadecimal") from error


def write_token_shard(
    documents: Iterable[str],
    tokenizer: Tokenizer,
    output_path: Path,
    *,
    split: SplitName,
    tokenizer_sha256: str | None = None,
    source_sha256: str | None = None,
    min_length: int = 1,
) -> TokenShardManifest:
    """Normalize documents and atomically write one uint16 token shard in a single pass."""

    if split not in {"train", "validation", "test"}:
        raise ValueError(f"invalid split: {split}")
    if min_length <= 0:
        raise ValueError("min_length must be positive")
    if tokenizer_sha256 is None:
        tokenizer_sha256 = hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()
    _validate_sha256(tokenizer_sha256, "tokenizer_sha256")
    if source_sha256 is not None:
        _validate_sha256(source_sha256, "source_sha256")

    destination = Path(output_path).resolve()
    if destination.suffix != ".bin":
        raise ValueError("token shard output must use the .bin suffix")
    destination.parent.mkdir(parents=True, exist_ok=True)

    observed_hashes: set[bytes] = set()
    computed_source_digest = hashlib.sha256() if source_sha256 is None else None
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
                encoded_text = text.encode("utf-8")
                text_hash = hashlib.sha256(encoded_text).digest()
                if text_hash in observed_hashes:
                    continue
                observed_hashes.add(text_hash)
                if computed_source_digest is not None:
                    computed_source_digest.update(encoded_text)
                    computed_source_digest.update(b"\0")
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
    os.replace(temporary_path, destination)

    resolved_source_sha256 = (
        source_sha256 if source_sha256 is not None else computed_source_digest.hexdigest()
    )
    _validate_sha256(resolved_source_sha256, "source_sha256")

    manifest_path = destination.with_suffix(".manifest.json")
    manifest = TokenShardManifest(
        schema_version=1,
        manifest_path=manifest_path,
        path=destination,
        dtype="uint16",
        endianness="little",
        split=split,
        token_count=token_count,
        byte_count=destination.stat().st_size,
        document_count=document_count,
        normalized_character_count=normalized_character_count,
        source_sha256=resolved_source_sha256,
        tokenizer_sha256=tokenizer_sha256,
        eos_id=SPECIAL_TOKEN_IDS["<|eos|>"],
    )
    if manifest.byte_count != manifest.token_count * 2:
        raise RuntimeError("written shard byte count does not match uint16 token count")

    payload = json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        delete=False,
    ) as temporary_manifest:
        temporary_manifest_path = Path(temporary_manifest.name)
        try:
            temporary_manifest.write(payload)
            temporary_manifest.flush()
            os.fsync(temporary_manifest.fileno())
        except BaseException:
            temporary_manifest_path.unlink(missing_ok=True)
            raise
    os.replace(temporary_manifest_path, manifest_path)
    return manifest


def load_token_shard_manifest(path: Path) -> TokenShardManifest:
    """Load a manifest and validate its referenced shard before returning it."""

    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("token shard schema_version must be 1")
    shard_file = raw.get("shard_file")
    if not isinstance(shard_file, str) or Path(shard_file).name != shard_file:
        raise ValueError("shard_file must be a filename beside the manifest")
    manifest = TokenShardManifest(
        schema_version=1,
        manifest_path=manifest_path,
        path=manifest_path.parent / shard_file,
        dtype=raw["dtype"],
        endianness=raw["endianness"],
        split=raw["split"],
        token_count=int(raw["token_count"]),
        byte_count=int(raw["byte_count"]),
        document_count=int(raw["document_count"]),
        normalized_character_count=int(raw["normalized_character_count"]),
        source_sha256=raw["source_sha256"],
        tokenizer_sha256=raw["tokenizer_sha256"],
        eos_id=int(raw["eos_id"]),
    )
    _validate_manifest(manifest)
    return manifest


def _validate_manifest(manifest: TokenShardManifest) -> None:
    if manifest.dtype != "uint16" or manifest.endianness != "little":
        raise ValueError("only little-endian uint16 shards are supported")
    if manifest.split not in {"train", "validation", "test"}:
        raise ValueError(f"invalid manifest split: {manifest.split}")
    if manifest.eos_id != SPECIAL_TOKEN_IDS["<|eos|>"]:
        raise ValueError("manifest EOS ID does not match Jay-LLM")
    _validate_sha256(manifest.source_sha256, "source_sha256")
    _validate_sha256(manifest.tokenizer_sha256, "tokenizer_sha256")
    if not manifest.path.is_file():
        raise FileNotFoundError(manifest.path)
    observed_bytes = manifest.path.stat().st_size
    if observed_bytes != manifest.byte_count or manifest.byte_count != manifest.token_count * 2:
        raise ValueError(
            f"shard byte count mismatch: manifest={manifest.byte_count}, observed={observed_bytes}"
        )


class TokenWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Read next-token windows lazily from one validated memmapped shard."""

    def __init__(
        self,
        manifest: TokenShardManifest,
        context_length: int,
        stride: int | None = None,
    ) -> None:
        _validate_manifest(manifest)
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if manifest.token_count < context_length + 1:
            raise ValueError("token shard needs at least context_length + 1 tokens")
        self.manifest = manifest
        self.context_length = context_length
        self.stride = context_length if stride is None else stride
        if self.stride <= 0:
            raise ValueError("stride must be positive")
        self._tokens = np.memmap(manifest.path, mode="r", dtype="<u2")
        self._length = 1 + (manifest.token_count - (context_length + 1)) // self.stride

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError(index)
        start = index * self.stride
        window = np.array(
            self._tokens[start : start + self.context_length + 1],
            dtype=np.int64,
            copy=True,
        )
        return torch.from_numpy(window[:-1]), torch.from_numpy(window[1:])
