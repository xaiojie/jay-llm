from pathlib import Path

import pytest

from jay_llm.config import ModelConfig, load_experiment_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_formal_config_has_frozen_model_values() -> None:
    cfg = load_experiment_config(PROJECT_ROOT / "configs/jay-llm-50m.yaml")

    assert cfg.model == ModelConfig(
        vocab_size=24_000,
        context_length=512,
        embedding_dim=512,
        num_layers=8,
        num_heads=8,
        ffn_hidden_dim=2_048,
        dropout=0.1,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )


def test_smoke_config_resolves_artifact_paths_from_project_root() -> None:
    cfg = load_experiment_config(PROJECT_ROOT / "configs/smoke.yaml")

    assert cfg.tokenizer_dir == PROJECT_ROOT / "outputs/m1-smoke/tokenizer"
    assert cfg.train_manifest == PROJECT_ROOT / "outputs/m1-smoke/data/train.manifest.json"
    assert cfg.output_dir == PROJECT_ROOT / "outputs/m1-smoke/run"
    assert cfg.training.max_runtime_minutes == 5.0


def test_model_config_rejects_indivisible_head_dimension() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(
            vocab_size=64,
            context_length=8,
            embedding_dim=30,
            num_layers=1,
            num_heads=8,
            ffn_hidden_dim=60,
            dropout=0.0,
            qkv_bias=False,
            tie_input_output_embeddings=False,
        )


def test_model_config_rejects_vocab_too_large_for_uint16() -> None:
    with pytest.raises(ValueError, match="65,535"):
        ModelConfig(
            vocab_size=65_536,
            context_length=8,
            embedding_dim=32,
            num_layers=1,
            num_heads=4,
            ffn_hidden_dim=64,
            dropout=0.0,
            qkv_bias=False,
            tie_input_output_embeddings=False,
        )


def test_config_rejects_training_over_thirty_minutes(tmp_path: Path) -> None:
    config_path = tmp_path / "unsafe.yaml"
    config_path.write_text(
        """
schema_version: 1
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
  warmup_ratio: 0.02
  weight_decay: 0.1
  betas: [0.9, 0.95]
  gradient_clip_norm: 1.0
  micro_batch_size: 2
  gradient_accumulation_steps: 1
  max_steps: 2
  max_runtime_minutes: 30.01
  seed: 123
  checkpoint_interval: 1
paths:
  tokenizer_dir: tokenizer
  train_manifest: train.manifest.json
  output_dir: run
prompt: Jay-LLM
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="30"):
        load_experiment_config(config_path)
