from pathlib import Path

import pytest
import torch

from jay_llm.checkpoint import TrainState
from jay_llm.completion_ui import BufferedTokenDecoder, CompletionSettings, build_intro
from jay_llm.config import ExperimentConfig, ModelConfig, TrainingConfig
from jay_llm.inference import InferenceRuntime
from jay_llm.model import GPTModel
from jay_llm.tokenizer import load_tokenizer, train_tokenizer


@pytest.fixture
def tokenizer(tmp_path: Path):
    source_path = tmp_path / "source.txt"
    source_path.write_text("中", encoding="utf-8")
    output_dir = tmp_path / "tokenizer"
    train_tokenizer([source_path], output_dir, vocab_size=260)
    return load_tokenizer(output_dir / "tokenizer.json")


@pytest.fixture
def runtime(tokenizer, tmp_path: Path) -> InferenceRuntime:
    model_config = ModelConfig(
        vocab_size=260,
        context_length=8,
        embedding_dim=16,
        num_layers=1,
        num_heads=4,
        ffn_hidden_dim=32,
        dropout=0.0,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )
    training_config = TrainingConfig(
        learning_rate=0.001,
        min_lr_ratio=0.1,
        warmup_ratio=0.0,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        gradient_clip_norm=1.0,
        micro_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=2,
        max_runtime_minutes=1.0,
        seed=123,
        checkpoint_interval=1,
    )
    config = ExperimentConfig(
        model=model_config,
        training=training_config,
        tokenizer_dir=tmp_path / "tokenizer",
        train_manifest=tmp_path / "train.manifest.json",
        output_dir=tmp_path / "run",
        prompt="Jay-LLM 是",
    )
    return InferenceRuntime(
        config=config,
        tokenizer=tokenizer,
        model=GPTModel(model_config),
        device=torch.device("cpu"),
        state=TrainState(step=40, tokens_seen=5120),
    )


def test_completion_settings_defaults(tmp_path: Path) -> None:
    settings = CompletionSettings.from_env({}, project_root=tmp_path)

    assert settings.config_path == tmp_path / "configs/smoke.yaml"
    assert settings.checkpoint_path == (
        tmp_path / "outputs/m1-smoke/run/checkpoints/step-000040.pt"
    )
    assert settings.requested_device == "auto"
    assert settings.max_new_tokens == 16
    assert settings.temperature == 0.0
    assert settings.top_k is None


def test_completion_settings_resolve_custom_relative_paths(tmp_path: Path) -> None:
    settings = CompletionSettings.from_env(
        {
            "JAY_LLM_CONFIG": "configs/custom.yaml",
            "JAY_LLM_CHECKPOINT": "outputs/custom.pt",
            "JAY_LLM_DEVICE": "mps",
            "JAY_LLM_MAX_NEW_TOKENS": "7",
            "JAY_LLM_TEMPERATURE": "0.8",
            "JAY_LLM_TOP_K": "12",
        },
        project_root=tmp_path,
    )

    assert settings.config_path == tmp_path / "configs/custom.yaml"
    assert settings.checkpoint_path == tmp_path / "outputs/custom.pt"
    assert settings.requested_device == "mps"
    assert settings.max_new_tokens == 7
    assert settings.temperature == 0.8
    assert settings.top_k == 12


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"JAY_LLM_DEVICE": "metal"}, "JAY_LLM_DEVICE"),
        ({"JAY_LLM_MAX_NEW_TOKENS": "0"}, "JAY_LLM_MAX_NEW_TOKENS"),
        ({"JAY_LLM_MAX_NEW_TOKENS": "many"}, "JAY_LLM_MAX_NEW_TOKENS"),
        ({"JAY_LLM_TEMPERATURE": "-0.1"}, "JAY_LLM_TEMPERATURE"),
        ({"JAY_LLM_TEMPERATURE": "nan"}, "JAY_LLM_TEMPERATURE"),
        ({"JAY_LLM_TEMPERATURE": "warm"}, "JAY_LLM_TEMPERATURE"),
        ({"JAY_LLM_TOP_K": "0"}, "JAY_LLM_TOP_K"),
        ({"JAY_LLM_TOP_K": "all"}, "JAY_LLM_TOP_K"),
    ],
)
def test_completion_settings_reject_invalid_values(
    tmp_path: Path,
    env: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CompletionSettings.from_env(env, project_root=tmp_path)


def test_buffered_decoder_waits_for_complete_unicode(tokenizer) -> None:
    token_ids = tokenizer.encode("中", add_special_tokens=False).ids
    assert len(token_ids) == 3
    decoder = BufferedTokenDecoder(tokenizer)

    pieces = [decoder.push(token_id) for token_id in token_ids]

    assert "\ufffd" not in "".join(pieces)
    assert "".join(pieces) + decoder.flush() == "中"


def test_buffered_decoder_discards_incomplete_unicode_on_flush(tokenizer) -> None:
    token_ids = tokenizer.encode("中", add_special_tokens=False).ids
    decoder = BufferedTokenDecoder(tokenizer)

    assert decoder.push(token_ids[0]) == ""
    assert decoder.flush() == ""


def test_intro_identifies_runtime_and_completion_limits(
    runtime: InferenceRuntime,
    tmp_path: Path,
) -> None:
    settings = CompletionSettings.from_env({}, project_root=tmp_path)

    intro = build_intro(runtime, settings)

    assert "Jay-LLM M1.5 本地续写演示" in intro
    assert "`cpu`" in intro
    assert "step `40`" in intro
    assert "上下文长度：`8` token" in intro
    assert "每条输入独立处理" in intro
    assert "不是聊天模型" in intro
