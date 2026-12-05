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


def write_experiment_yaml(
    tmp_path: Path,
    *,
    validation_manifest: str,
    test_manifest: str,
    validation_batches: int,
) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(
        f"""schema_version: 1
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
  warmup_ratio: 0.0
  weight_decay: 0.0
  betas: [0.9, 0.95]
  gradient_clip_norm: 1.0
  micro_batch_size: 1
  gradient_accumulation_steps: 1
  max_steps: 2
  max_runtime_minutes: 1.0
  seed: 123
  checkpoint_interval: 1
paths:
  tokenizer_dir: tokenizer
  train_manifest: data/train.manifest.json
  validation_manifest: {validation_manifest}
  test_manifest: {test_manifest}
  output_dir: run
evaluation:
  validation_batches: {validation_batches}
prompt: Jay-LLM
""",
        encoding="utf-8",
    )
    return path


def test_config_loads_optional_validation_test_and_evaluation_values(
    tmp_path: Path,
) -> None:
    path = write_experiment_yaml(
        tmp_path,
        validation_manifest="data/validation.manifest.json",
        test_manifest="data/test.manifest.json",
        validation_batches=16,
    )

    config = load_experiment_config(path)

    assert config.validation_manifest == tmp_path / "data/validation.manifest.json"
    assert config.test_manifest == tmp_path / "data/test.manifest.json"
    assert config.validation_batches == 16


def test_existing_smoke_config_keeps_optional_defaults() -> None:
    config = load_experiment_config(PROJECT_ROOT / "configs/smoke.yaml")

    assert config.validation_manifest is None
    assert config.test_manifest is None
    assert config.validation_batches == 1


@pytest.mark.parametrize("value", [0, -1])
def test_config_rejects_nonpositive_validation_batches(
    tmp_path: Path,
    value: int,
) -> None:
    path = write_experiment_yaml(
        tmp_path,
        validation_manifest="data/validation.manifest.json",
        test_manifest="data/test.manifest.json",
        validation_batches=value,
    )

    with pytest.raises(ValueError, match="validation_batches"):
        load_experiment_config(path)


def test_config_rejects_non_mapping_evaluation(tmp_path: Path) -> None:
    path = write_experiment_yaml(
        tmp_path,
        validation_manifest="data/validation.manifest.json",
        test_manifest="data/test.manifest.json",
        validation_batches=16,
    )
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(
            "evaluation:\n  validation_batches: 16",
            "evaluation: []",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="evaluation"):
        load_experiment_config(path)


def test_m2_pilot_config_is_bounded_and_has_validation_paths() -> None:
    config = load_experiment_config(PROJECT_ROOT / "configs/m2-pilot-7m.yaml")

    assert config.model == ModelConfig(
        vocab_size=24_000,
        context_length=128,
        embedding_dim=128,
        num_layers=4,
        num_heads=4,
        ffn_hidden_dim=512,
        dropout=0.1,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )
    assert config.training.micro_batch_size == 8
    assert config.training.gradient_accumulation_steps == 4
    assert config.training.max_steps == 256
    assert config.training.max_runtime_minutes == 20.0
    assert config.validation_batches == 16
    assert config.validation_manifest is not None
    assert config.validation_manifest.name == "validation.manifest.json"
    assert config.test_manifest is not None
    assert config.test_manifest.name == "test.manifest.json"
