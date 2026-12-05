import json
import random
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset

from jay_llm.config import ModelConfig, TrainingConfig
from jay_llm.model import GPTModel
from jay_llm.train import evaluate_loss, train_steps

TOKENIZER_SHA = "c" * 64


class RepeatedPatternDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, length: int = 4) -> None:
        tokens = torch.tensor([4, 5, 6, 7, 4, 5, 6, 7, 4])
        self.inputs = tokens[:-1]
        self.targets = tokens[1:]
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < self.length:
            raise IndexError(index)
        return self.inputs.clone(), self.targets.clone()


def model_config(*, dropout: float = 0.0) -> ModelConfig:
    return ModelConfig(
        vocab_size=16,
        context_length=8,
        embedding_dim=32,
        num_layers=1,
        num_heads=4,
        ffn_hidden_dim=64,
        dropout=dropout,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )


def training_config(
    *,
    max_steps: int,
    checkpoint_interval: int,
    gradient_accumulation_steps: int = 1,
) -> TrainingConfig:
    return TrainingConfig(
        learning_rate=0.02,
        min_lr_ratio=0.2,
        warmup_ratio=0.1,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        gradient_clip_norm=1.0,
        micro_batch_size=4,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        max_runtime_minutes=1.0,
        seed=123,
        checkpoint_interval=checkpoint_interval,
    )


def test_single_batch_loss_drops_by_at_least_half_and_metrics_are_complete(
    tmp_path: Path,
) -> None:
    random.seed(123)
    torch.manual_seed(123)
    model = GPTModel(model_config())

    result = train_steps(
        model,
        RepeatedPatternDataset(),
        model_config(),
        training_config(max_steps=40, checkpoint_interval=20),
        TOKENIZER_SHA,
        tmp_path,
        device=torch.device("cpu"),
        target_steps=40,
        overfit_single_batch=True,
    )

    assert result.final_loss < result.initial_loss * 0.5
    assert result.state.step == 40
    assert result.latest_checkpoint == tmp_path / "checkpoints/step-000040.pt"
    rows = [json.loads(line) for line in result.metrics_path.read_text().splitlines()]
    assert len(rows) == 40
    assert set(rows[-1]) >= {
        "step",
        "train_loss",
        "perplexity",
        "tokens_per_second",
        "tokens_seen",
        "learning_rate",
        "elapsed_seconds",
    }
    assert rows[-1]["tokens_seen"] == 40 * 4 * 8


def run_branch(directory: Path, *, exit_and_resume: bool):
    random.seed(456)
    torch.manual_seed(456)
    config = model_config(dropout=0.2)
    settings = training_config(max_steps=6, checkpoint_interval=4)
    dataset = RepeatedPatternDataset(length=7)
    model = GPTModel(config)

    if exit_and_resume:
        first = train_steps(
            model,
            dataset,
            config,
            settings,
            TOKENIZER_SHA,
            directory,
            device=torch.device("cpu"),
            target_steps=4,
        )
        model = GPTModel(config)
        result = train_steps(
            model,
            dataset,
            config,
            settings,
            TOKENIZER_SHA,
            directory,
            device=torch.device("cpu"),
            target_steps=6,
            resume_path=first.latest_checkpoint,
        )
    else:
        result = train_steps(
            model,
            dataset,
            config,
            settings,
            TOKENIZER_SHA,
            directory,
            device=torch.device("cpu"),
            target_steps=6,
        )
    parameters = [parameter.detach().clone() for parameter in model.parameters()]
    return result, parameters


def test_resume_matches_uninterrupted_updates_with_dropout(tmp_path: Path) -> None:
    uninterrupted, expected_parameters = run_branch(
        tmp_path / "uninterrupted",
        exit_and_resume=False,
    )
    resumed, actual_parameters = run_branch(tmp_path / "resumed", exit_and_resume=True)

    assert resumed.state == uninterrupted.state
    assert resumed.final_loss == pytest.approx(uninterrupted.final_loss, rel=0, abs=1e-7)
    for expected, actual in zip(expected_parameters, actual_parameters, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


def test_gradient_accumulation_advances_micro_batch_and_token_counters(tmp_path: Path) -> None:
    torch.manual_seed(123)
    settings = training_config(
        max_steps=1,
        checkpoint_interval=1,
        gradient_accumulation_steps=2,
    )

    result = train_steps(
        GPTModel(model_config()),
        RepeatedPatternDataset(),
        model_config(),
        settings,
        TOKENIZER_SHA,
        tmp_path,
        device=torch.device("cpu"),
        target_steps=1,
    )

    assert result.state.micro_batches_seen == 2
    assert result.state.tokens_seen == 2 * 4 * 8


class AlternatingPatternDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self) -> None:
        self.examples = (
            (
                torch.tensor([4, 5, 6, 7, 4, 5, 6, 7]),
                torch.tensor([5, 6, 7, 4, 5, 6, 7, 4]),
            ),
            (
                torch.tensor([8, 9, 10, 11, 8, 9, 10, 11]),
                torch.tensor([9, 10, 11, 8, 9, 10, 11, 8]),
            ),
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = self.examples[index]
        return inputs.clone(), targets.clone()


def test_evaluate_loss_averages_requested_batches() -> None:
    torch.manual_seed(123)
    config = model_config()
    model = GPTModel(config)
    dataset = AlternatingPatternDataset()

    first = evaluate_loss(
        model,
        dataset,
        micro_batch_size=1,
        micro_batch_index=0,
        device=torch.device("cpu"),
        num_batches=1,
    )
    second = evaluate_loss(
        model,
        dataset,
        micro_batch_size=1,
        micro_batch_index=1,
        device=torch.device("cpu"),
        num_batches=1,
    )
    first_two = evaluate_loss(
        model,
        dataset,
        micro_batch_size=1,
        micro_batch_index=0,
        device=torch.device("cpu"),
        num_batches=2,
    )

    assert first_two == pytest.approx((first + second) / 2)


def test_runtime_limit_returns_and_saves_completed_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter((0.0, 0.0, 0.0, 120.0, 120.0, 120.0))
    monkeypatch.setattr("jay_llm.train.time.monotonic", lambda: next(clock))
    settings = training_config(max_steps=2, checkpoint_interval=2)

    result = train_steps(
        GPTModel(model_config()),
        RepeatedPatternDataset(),
        model_config(),
        settings,
        TOKENIZER_SHA,
        tmp_path,
        device=torch.device("cpu"),
        target_steps=2,
    )

    assert result.state.step == 1
    assert result.stopped_early
    assert result.stop_reason == "max_runtime_minutes"
    assert result.latest_checkpoint.name == "step-000001.pt"
