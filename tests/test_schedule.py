import pytest
import torch
from torch.optim import AdamW

from jay_llm.schedule import WarmupCosineScheduler


def build_optimizer() -> AdamW:
    return AdamW([torch.nn.Parameter(torch.ones(()))], lr=1.0)


def test_schedule_hits_warmup_peak_and_cosine_floor() -> None:
    scheduler = WarmupCosineScheduler(
        build_optimizer(),
        total_steps=10,
        warmup_steps=2,
        peak_lr=1.0,
        min_lr=0.1,
    )

    values = [scheduler.step() for _ in range(10)]

    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.1)
    assert all(left >= right for left, right in zip(values[1:-1], values[2:], strict=True))


def test_schedule_without_warmup_starts_at_peak() -> None:
    scheduler = WarmupCosineScheduler(
        build_optimizer(),
        total_steps=3,
        warmup_steps=0,
        peak_lr=1.0,
        min_lr=0.1,
    )

    assert [scheduler.step() for _ in range(3)] == pytest.approx([1.0, 0.55, 0.1])


def test_schedule_state_round_trip_preserves_next_learning_rate() -> None:
    original = WarmupCosineScheduler(
        build_optimizer(),
        total_steps=6,
        warmup_steps=2,
        peak_lr=1.0,
        min_lr=0.1,
    )
    original.step()
    original.step()
    state = original.state_dict()

    restored = WarmupCosineScheduler(
        build_optimizer(),
        total_steps=6,
        warmup_steps=2,
        peak_lr=1.0,
        min_lr=0.1,
    )
    restored.load_state_dict(state)

    assert restored.state_dict() == state
    assert restored.step() == pytest.approx(original.step())


def test_schedule_refuses_steps_beyond_frozen_total() -> None:
    scheduler = WarmupCosineScheduler(
        build_optimizer(),
        total_steps=1,
        warmup_steps=0,
        peak_lr=1.0,
        min_lr=0.1,
    )
    scheduler.step()

    with pytest.raises(RuntimeError, match="total_steps"):
        scheduler.step()
