import pytest
import torch
from torch import nn

from jay_llm.generation import generate, stream_generate


class NextTokenModel(nn.Module):
    def __init__(self, next_tokens: list[int], vocab_size: int = 16) -> None:
        super().__init__()
        self.next_tokens = next_tokens
        self.vocab_size = vocab_size
        self.calls = 0
        self.observed_lengths: list[int] = []

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.observed_lengths.append(input_ids.shape[1])
        token = self.next_tokens[min(self.calls, len(self.next_tokens) - 1)]
        self.calls += 1
        logits = torch.full((*input_ids.shape, self.vocab_size), -100.0)
        logits[:, -1, token] = 100.0
        return logits


class FailingModel(nn.Module):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("generation failed")


def test_stream_generation_yields_tokens_through_eos() -> None:
    model = NextTokenModel([5, 3, 9])

    tokens = list(
        stream_generate(
            model,
            torch.tensor([[2]]),
            max_new_tokens=5,
            context_length=8,
            eos_id=3,
        )
    )

    assert [token.tolist() for token in tokens] == [[[5]], [[3]]]
    assert model.calls == 2


def test_stream_generation_restores_training_mode() -> None:
    model = NextTokenModel([5])
    model.train()

    list(
        stream_generate(
            model,
            torch.tensor([[2]]),
            max_new_tokens=1,
            context_length=8,
        )
    )

    assert model.training


def test_stream_generation_restores_training_mode_after_error() -> None:
    model = FailingModel()
    model.train()

    with pytest.raises(RuntimeError, match="generation failed"):
        list(
            stream_generate(
                model,
                torch.tensor([[2]]),
                max_new_tokens=1,
                context_length=8,
            )
        )

    assert model.training


def test_greedy_generation_appends_and_stops_at_eos() -> None:
    model = NextTokenModel([5, 3, 9])

    result = generate(
        model,
        torch.tensor([[2]]),
        max_new_tokens=5,
        context_length=8,
        temperature=0.0,
        eos_id=3,
    )

    assert result.tolist() == [[2, 5, 3]]
    assert model.calls == 2


def test_generation_left_crops_model_context() -> None:
    model = NextTokenModel([7])

    result = generate(
        model,
        torch.tensor([[1, 2, 3, 4, 5]]),
        max_new_tokens=1,
        context_length=3,
    )

    assert result.tolist() == [[1, 2, 3, 4, 5, 7]]
    assert model.observed_lengths == [3]


def test_top_k_one_is_deterministic_with_positive_temperature() -> None:
    model = NextTokenModel([11])

    result = generate(
        model,
        torch.tensor([[2]]),
        max_new_tokens=1,
        context_length=8,
        temperature=0.8,
        top_k=1,
    )

    assert result.tolist() == [[2, 11]]


@pytest.mark.parametrize(
    ("temperature", "top_k", "message"),
    [(-0.1, None, "temperature"), (0.0, 0, "top_k")],
)
def test_generation_rejects_invalid_sampling_values(
    temperature: float,
    top_k: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        generate(
            NextTokenModel([1]),
            torch.tensor([[2]]),
            max_new_tokens=1,
            context_length=8,
            temperature=temperature,
            top_k=top_k,
        )


@pytest.mark.parametrize(
    ("temperature", "top_k", "message"),
    [(-0.1, None, "temperature"), (0.0, 0, "top_k")],
)
def test_stream_generation_rejects_invalid_sampling_values(
    temperature: float,
    top_k: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        list(
            stream_generate(
                NextTokenModel([1]),
                torch.tensor([[2]]),
                max_new_tokens=1,
                context_length=8,
                temperature=temperature,
                top_k=top_k,
            )
        )
