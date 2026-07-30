import torch

from jay_llm.config import ModelConfig
from jay_llm.model import GPTModel


def tiny_model_config(*, dropout: float = 0.0) -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        context_length=8,
        embedding_dim=32,
        num_layers=2,
        num_heads=4,
        ffn_hidden_dim=96,
        dropout=dropout,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )


def test_future_tokens_do_not_change_past_logits() -> None:
    torch.manual_seed(123)
    model = GPTModel(tiny_model_config()).eval()
    original = torch.tensor([[4, 5, 6, 7]])
    changed_future = torch.tensor([[4, 5, 19, 23]])

    with torch.no_grad():
        original_logits = model(original)
        changed_logits = model(changed_future)

    torch.testing.assert_close(
        original_logits[:, :2],
        changed_logits[:, :2],
        rtol=0,
        atol=1e-6,
    )


def test_attention_model_preserves_batch_and_time_dimensions() -> None:
    model = GPTModel(tiny_model_config())

    logits = model(torch.randint(0, 64, (3, 5)))

    assert logits.shape == (3, 5, 64)
