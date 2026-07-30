import random
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.optim import AdamW

from jay_llm.checkpoint import TrainState, load_checkpoint, save_checkpoint
from jay_llm.config import ModelConfig, TrainingConfig
from jay_llm.model import GPTModel, language_model_loss
from jay_llm.schedule import WarmupCosineScheduler

TOKENIZER_SHA = "a" * 64
FIXED_INPUT = torch.tensor([[4, 5, 6, 7]])


def model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        context_length=8,
        embedding_dim=24,
        num_layers=1,
        num_heads=4,
        ffn_hidden_dim=48,
        dropout=0.0,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )


def training_config() -> TrainingConfig:
    return TrainingConfig(
        learning_rate=0.01,
        min_lr_ratio=0.1,
        warmup_ratio=0.2,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        gradient_clip_norm=1.0,
        micro_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=5,
        max_runtime_minutes=1.0,
        seed=123,
        checkpoint_interval=1,
    )


def build_training_objects():
    config = model_config()
    settings = training_config()
    model = GPTModel(config)
    optimizer = AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        betas=settings.betas,
        weight_decay=settings.weight_decay,
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        total_steps=settings.max_steps,
        warmup_steps=1,
        peak_lr=settings.learning_rate,
        min_lr=settings.learning_rate * settings.min_lr_ratio,
    )
    return model, optimizer, scheduler


def take_one_update(model, optimizer, scheduler) -> float:
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    targets = torch.tensor([[5, 6, 7, 8]])
    loss = language_model_loss(model(FIXED_INPUT), targets, ignore_index=0)
    loss.backward()
    optimizer.step()
    return loss.item()


def assert_optimizer_states_match(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    assert expected["param_groups"] == actual["param_groups"]
    assert expected["state"].keys() == actual["state"].keys()
    for parameter_id in expected["state"]:
        assert expected["state"][parameter_id].keys() == actual["state"][parameter_id].keys()
        for key, expected_value in expected["state"][parameter_id].items():
            actual_value = actual["state"][parameter_id][key]
            if isinstance(expected_value, torch.Tensor):
                torch.testing.assert_close(actual_value, expected_value)
            else:
                assert actual_value == expected_value


def test_checkpoint_restores_all_training_and_rng_state(tmp_path: Path) -> None:
    random.seed(123)
    torch.manual_seed(123)
    model, optimizer, scheduler = build_training_objects()
    last_loss = take_one_update(model, optimizer, scheduler)
    state = TrainState(step=1, tokens_seen=4, micro_batches_seen=1, last_loss=last_loss)
    expected_logits = model(FIXED_INPUT).detach().clone()
    expected_optimizer = optimizer.state_dict()
    expected_scheduler = scheduler.state_dict()
    checkpoint_path = tmp_path / "step-000001.pt"

    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        state,
        model_config(),
        training_config(),
        TOKENIZER_SHA,
    )
    expected_python_random = random.random()
    expected_torch_random = torch.rand(3)

    random.random()
    torch.rand(3)
    restored_model, restored_optimizer, restored_scheduler = build_training_objects()
    restored_state = load_checkpoint(
        checkpoint_path,
        restored_model,
        restored_optimizer,
        restored_scheduler,
        model_config(),
        training_config(),
        TOKENIZER_SHA,
    )

    torch.testing.assert_close(restored_model(FIXED_INPUT), expected_logits)
    assert_optimizer_states_match(expected_optimizer, restored_optimizer.state_dict())
    assert restored_scheduler.state_dict() == expected_scheduler
    assert restored_state == state
    assert random.random() == expected_python_random
    torch.testing.assert_close(torch.rand(3), expected_torch_random)
    assert list(tmp_path.glob("*.tmp")) == []


def test_checkpoint_rejects_tokenizer_mismatch_before_mutating_model(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model, optimizer, scheduler = build_training_objects()
    checkpoint_path = tmp_path / "step-000000.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        TrainState(),
        model_config(),
        training_config(),
        TOKENIZER_SHA,
    )
    restored_model, restored_optimizer, restored_scheduler = build_training_objects()
    before = [parameter.detach().clone() for parameter in restored_model.parameters()]

    with pytest.raises(ValueError, match="tokenizer"):
        load_checkpoint(
            checkpoint_path,
            restored_model,
            restored_optimizer,
            restored_scheduler,
            model_config(),
            training_config(),
            "b" * 64,
        )

    for expected, actual in zip(before, restored_model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_checkpoint_restores_rng_when_model_is_loaded_on_mps(tmp_path: Path) -> None:
    device = torch.device("mps")
    model, optimizer, scheduler = build_training_objects()
    model.to(device)
    checkpoint_path = tmp_path / "step-000000.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        TrainState(),
        model_config(),
        training_config(),
        TOKENIZER_SHA,
    )
    restored_model, restored_optimizer, restored_scheduler = build_training_objects()
    restored_model.to(device)

    restored_state = load_checkpoint(
        checkpoint_path,
        restored_model,
        restored_optimizer,
        restored_scheduler,
        model_config(),
        training_config(),
        TOKENIZER_SHA,
        map_location=device,
    )

    assert restored_state == TrainState()
