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

- `configs/smoke.yaml`: 167,296 parameters, 40 optimizer steps, 5-minute hard ceiling.
- `configs/jay-llm-50m.yaml`: 24K vocabulary, 512 context, 512 embedding, 8 layers, 8 heads, independent output head. This config is not run in M0/M1.

The design freeze and executable implementation plan are in `docs/superpowers/`.

## M1 reproducible workflow

```bash
uv run python scripts/train_tokenizer.py \
  --input tests/fixtures/m1_smoke.txt \
  --output outputs/m1-smoke/tokenizer \
  --vocab-size 512

uv run python scripts/pretokenize.py \
  --input tests/fixtures/m1_smoke.txt \
  --tokenizer outputs/m1-smoke/tokenizer/tokenizer.json \
  --output outputs/m1-smoke/data/train.bin \
  --split train

uv run python scripts/check_mps.py --config configs/smoke.yaml

uv run python scripts/train.py \
  --config configs/smoke.yaml \
  --device mps \
  --max-steps 20 \
  --overfit-single-batch

uv run python scripts/train.py \
  --config configs/smoke.yaml \
  --device mps \
  --resume outputs/m1-smoke/run/checkpoints/step-000020.pt \
  --max-steps 40 \
  --overfit-single-batch

uv run python scripts/generate.py \
  --config configs/smoke.yaml \
  --device mps \
  --checkpoint outputs/m1-smoke/run/checkpoints/step-000040.pt \
  --prompt 'Jay-LLM'
```

## Measured M1 result

On 2026-07-30, the explicit MPS run trained 20 steps from loss 6.26346 to 0.22755, then a new process resumed the complete checkpoint and reached step 40, 5,120 cumulative tokens, and loss 0.02950. The two bounded training segments took 2.11 and 1.77 seconds inside the trainer. The resumed checkpoint generated:

```text
Jay-LLM 生命周期并形成可继续扩展的敂敂
```

This is evidence that the tiny pipeline can memorize and resume, not evidence of language quality or a completed `Jay-LLM-50M` model.

## Data policy

Only the tracked, local M1 fixture may be used in this phase. It is derived from user-provided technical handoff prose and is not approved as formal pretraining data. See `docs/data-policy.md`.
