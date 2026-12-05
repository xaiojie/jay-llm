from pathlib import Path

import pytest
import torch
import torch.nn.functional as functional

from jay_llm.config import ModelConfig, load_experiment_config
from jay_llm.model import GPTModel, count_parameters, language_model_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def tiny_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        context_length=8,
        embedding_dim=32,
        num_layers=1,
        num_heads=4,
        ffn_hidden_dim=64,
        dropout=0.0,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )


def test_tiny_forward_backward_has_finite_gradients() -> None:
    torch.manual_seed(123)
    model = GPTModel(tiny_model_config())
    inputs = torch.randint(0, 64, (2, 8))
    targets = torch.randint(0, 64, (2, 8))

    loss = language_model_loss(model(inputs), targets, ignore_index=0)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_language_model_loss_ignores_padding_targets() -> None:
    logits = torch.tensor([[[3.0, 0.0], [0.0, 3.0]]])

    with_padding = language_model_loss(logits, torch.tensor([[0, 1]]), ignore_index=0)
    final_position_only = functional.cross_entropy(logits[:, 1], torch.tensor([1]))

    assert with_padding.item() == pytest.approx(final_position_only.item())


def test_model_rejects_sequence_longer_than_context() -> None:
    model = GPTModel(tiny_model_config())

    with pytest.raises(ValueError, match="context_length"):
        model(torch.randint(0, 64, (1, 9)))


def test_formal_model_parameter_count_is_frozen_and_embeddings_are_unbound() -> None:
    config = load_experiment_config(PROJECT_ROOT / "configs/jay-llm-50m.yaml").model
    model = GPTModel(config)

    assert count_parameters(model) == 50_045_952
    assert 45_000_000 <= count_parameters(model) <= 55_000_000
    assert model.token_embedding.weight.data_ptr() != model.output_head.weight.data_ptr()


def test_m2_model_parameter_count_is_exact() -> None:
    config = load_experiment_config(PROJECT_ROOT / "configs/m2-pilot-7m.yaml")

    assert count_parameters(GPTModel(config.model)) == 6_952_192
