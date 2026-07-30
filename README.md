# Jay-LLM

Jay-LLM is an independent, educational decoder-only GPT project. Its weights are initialized randomly; it does not wrap a cloud API, fine-tune Qwen, or use a hidden Transformers model implementation.

The current scope is M0/M1: establish a reproducible Apple Silicon environment and prove a tiny end-to-end loop for a temporary ByteLevel BPE tokenizer, pretokenized data, native PyTorch GPT training, checkpoint recovery, and generation. The formal `Jay-LLM-50M` corpus and training are deliberately deferred.

## Safety boundaries

- Do not edit the `rasbt/LLMs-from-scratch` reference checkout.
- Do not download corpus data or more than 1 GB total without a new decision.
- Do not start a run configured for more than 30 minutes. The M1 smoke config is capped at 5 minutes.
- Do not copy credentials or use cloud-generated training text.
- Do not interpret a tiny overfit result as evidence of general model quality.

## Environment

```bash
uv sync --group dev
uv run pytest
```

The project requires Python 3.12 and PyTorch 2.9 or newer. Runtime device priority is CUDA, then Apple MPS, then CPU. An explicit unavailable device is an error.

## Frozen configurations

- `configs/smoke.yaml`: approximately 0.3M parameters, 40 optimizer steps, 5-minute hard ceiling.
- `configs/jay-llm-50m.yaml`: 24K vocabulary, 512 context, 512 embedding, 8 layers, 8 heads, independent output head. This config is not run in M0/M1.

The design freeze and executable implementation plan are in `docs/superpowers/`.

## Data policy

Only the tracked, local M1 fixture may be used in this phase. It is derived from user-provided technical handoff prose and is not approved as formal pretraining data. See `docs/data-policy.md`.
