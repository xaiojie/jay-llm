"""Training and persistence for Jay-LLM ByteLevel BPE tokenizers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from tokenizers import Tokenizer
from tokenizers import __version__ as tokenizers_version
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKEN_IDS: Final[dict[str, int]] = {
    "<|pad|>": 0,
    "<|unk|>": 1,
    "<|bos|>": 2,
    "<|eos|>": 3,
}

TextIteratorFactory = Callable[[], Iterator[str]]


@dataclass(frozen=True, slots=True)
class TokenizerMetadata:
    """Measured facts needed to identify and validate a tokenizer."""

    schema_version: int
    tokenizer_type: str
    tokenizers_version: str
    requested_vocab_size: int
    vocab_size: int
    special_token_ids: dict[str, int]
    source_files: list[str]
    source_sha256: str
    tokenizer_sha256: str
    character_count: int
    token_count: int
    unk_count: int
    character_coverage: float
    compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


def _combined_source_sha256(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_inputs(paths: Sequence[Path], vocab_size: int) -> list[Path]:
    if vocab_size > 65_535:
        raise ValueError("vocab_size must not exceed 65,535")
    minimum_size = len(ByteLevel.alphabet()) + len(SPECIAL_TOKEN_IDS)
    if vocab_size < minimum_size:
        raise ValueError(f"vocab_size must be at least {minimum_size} for ByteLevel BPE")
    resolved = [Path(path).resolve() for path in paths]
    if not resolved:
        raise ValueError("at least one tokenizer training file is required")
    for path in resolved:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not any(path.stat().st_size for path in resolved):
        raise ValueError("tokenizer training files must not all be empty")
    return resolved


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
    observed = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKEN_IDS}
    if observed != SPECIAL_TOKEN_IDS:
        raise RuntimeError(
            f"special token IDs drifted: expected {SPECIAL_TOKEN_IDS}, observed {observed}"
        )
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError(
            f"tokenizer produced {tokenizer.get_vocab_size()} tokens, expected {vocab_size}"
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
    """Train a ByteLevel BPE tokenizer from a repeatable text iterator and record metadata."""

    paths = _validate_inputs(source_files, vocab_size)
    tokenizer, trainer = _new_bytelevel_bpe(vocab_size)
    tokenizer.train_from_iterator(iterator_factory(), trainer=trainer)
    _validate_special_ids_and_vocab(tokenizer, vocab_size)
    tokenizer_path = _save_tokenizer(tokenizer, output_dir)

    character_count = 0
    token_count = 0
    unk_count = 0
    unk_id = SPECIAL_TOKEN_IDS["<|unk|>"]
    for text in iterator_factory():
        character_count += len(text)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        token_count += len(ids)
        unk_count += ids.count(unk_id)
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
        json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def train_tokenizer(
    input_paths: Sequence[Path],
    output_dir: Path,
    vocab_size: int,
) -> TokenizerMetadata:
    """Train a deterministic ByteLevel BPE tokenizer from plaintext files."""

    paths = _validate_inputs(input_paths, vocab_size)

    def iterator_factory() -> Iterator[str]:
        for path in paths:
            yield path.read_text(encoding="utf-8")

    return train_tokenizer_from_iterator(
        iterator_factory,
        output_dir,
        vocab_size,
        source_files=paths,
    )


def load_tokenizer(path: Path) -> Tokenizer:
    """Load a persisted tokenizer JSON file."""

    tokenizer_path = Path(path)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    return Tokenizer.from_file(str(tokenizer_path))


def encode_document(tokenizer: Tokenizer, text: str) -> list[int]:
    """Encode one document and append exactly one document-boundary EOS."""

    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id != SPECIAL_TOKEN_IDS["<|eos|>"]:
        raise ValueError("tokenizer has an invalid or missing EOS ID")
    return [*tokenizer.encode(text, add_special_tokens=False).ids, eos_id]
