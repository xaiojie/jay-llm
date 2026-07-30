import hashlib
from pathlib import Path

import pytest
import torch
import yaml

from jay_llm.checkpoint import TrainState, save_checkpoint
from jay_llm.config import load_experiment_config
from jay_llm.inference import InferenceRuntime, load_inference_runtime
from jay_llm.model import GPTModel
from jay_llm.tokenizer import SPECIAL_TOKEN_IDS, train_tokenizer
from jay_llm.train import build_optimizer_and_scheduler


def _config_mapping(vocab_size: int) -> dict:
    return {
        "schema_version": 1,
        "model": {
            "vocab_size": vocab_size,
            "context_length": 8,
            "embedding_dim": 16,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_hidden_dim": 32,
            "dropout": 0.0,
            "qkv_bias": False,
            "tie_input_output_embeddings": False,
        },
        "training": {
            "learning_rate": 0.001,
            "min_lr_ratio": 0.1,
            "warmup_ratio": 0.0,
            "weight_decay": 0.0,
            "betas": [0.9, 0.95],
            "gradient_clip_norm": 1.0,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "max_steps": 2,
            "max_runtime_minutes": 1.0,
            "seed": 123,
            "checkpoint_interval": 1,
        },
        "paths": {
            "tokenizer_dir": "outputs/tokenizer",
            "train_manifest": "outputs/data/train.manifest.json",
            "output_dir": "outputs/run",
        },
        "prompt": "Jay-LLM 是",
    }


def _write_config(project_root: Path, *, vocab_size: int, name: str = "smoke.yaml") -> Path:
    config_path = project_root / "configs" / name
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(_config_mapping(vocab_size), sort_keys=False),
        encoding="utf-8",
    )
    return config_path


@pytest.fixture
def runtime_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    source_path = tmp_path / "source.txt"
    source_path.write_text("Jay-LLM 是一个本地续写模型。", encoding="utf-8")
    tokenizer_dir = tmp_path / "outputs" / "tokenizer"
    train_tokenizer([source_path], tokenizer_dir, vocab_size=260)
    config_path = _write_config(tmp_path, vocab_size=260)
    config = load_experiment_config(config_path)
    model = GPTModel(config.model)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config.training)
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    checkpoint_path = tmp_path / "outputs" / "run" / "checkpoints" / "step-000000.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        TrainState(),
        config.model,
        config.training,
        tokenizer_sha256,
    )
    return config_path, checkpoint_path


@pytest.fixture
def runtime(runtime_artifacts: tuple[Path, Path]) -> InferenceRuntime:
    config_path, checkpoint_path = runtime_artifacts
    return load_inference_runtime(config_path, checkpoint_path, requested_device="cpu")


def test_runtime_loads_checkpoint_metadata(runtime: InferenceRuntime) -> None:
    assert runtime.device == torch.device("cpu")
    assert runtime.state == TrainState()
    assert runtime.tokenizer.get_vocab_size() == runtime.config.model.vocab_size == 260


def test_runtime_prepares_empty_prompt_as_bos(runtime: InferenceRuntime) -> None:
    prepared = runtime.prepare_prompt("   ")

    assert prepared.input_ids.tolist() == [[SPECIAL_TOKEN_IDS["<|bos|>"]]]
    assert prepared.original_token_count == 0
    assert not prepared.truncated
    assert prepared.input_ids.device == runtime.device


def test_runtime_left_truncates_long_prompt(runtime: InferenceRuntime) -> None:
    prepared = runtime.prepare_prompt("Jay-LLM " * 20)

    assert prepared.original_token_count > runtime.config.model.context_length
    assert prepared.input_ids.shape == (1, runtime.config.model.context_length)
    assert prepared.truncated
    assert prepared.input_ids.device == runtime.device


def test_runtime_rejects_tokenizer_model_vocab_mismatch(
    runtime_artifacts: tuple[Path, Path],
) -> None:
    config_path, checkpoint_path = runtime_artifacts
    mismatch_path = _write_config(config_path.parents[1], vocab_size=261, name="mismatch.yaml")

    with pytest.raises(ValueError, match="vocab_size"):
        load_inference_runtime(mismatch_path, checkpoint_path, requested_device="cpu")
