# Jay-LLM

Jay-LLM is an independent, educational decoder-only GPT project. Its weights are initialized randomly; it does not wrap a cloud API, fine-tune Qwen, or use a hidden Transformers model implementation.

The current scope is M0/M1 plus an M1.5 localhost completion UI: establish a reproducible Apple Silicon environment, prove a tiny end-to-end loop for a temporary ByteLevel BPE tokenizer, pretokenized data, native PyTorch GPT training, checkpoint recovery, and generation, then expose that same checkpoint through a bounded Chainlit interface. The formal `Jay-LLM-50M` corpus and training are deliberately deferred.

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

## M1.5 本地续写界面

当前界面使用已有的 step-40 smoke checkpoint，不会下载其他模型，也不会启动训练。安装 UI 依赖并启动仅监听本机的服务：

```bash
uv sync --group dev --group ui

uv run --group ui chainlit run scripts/chat_app.py \
  --host 127.0.0.1 \
  --port 8000 \
  --headless
```

浏览器打开 <http://127.0.0.1:8000>，可以先尝试短提示 `Jay-LLM 是`。终端按 `Ctrl+C` 停止服务。

这是“文本续写”界面，不是聊天模型：

- 当前模型只有 167,296 个参数、32-token 上下文，并且只在极小 smoke 语料上训练了 40 步。
- 每条输入独立处理；界面里看得到的历史消息不会再次送入模型。
- 输入编码超过 32 token 时只保留最后 32 token，并在页面中显示截断提示。
- 问答、事实可靠性、指令遵循和多轮记忆需要后续正式预训练与指令微调。
- 服务配置只允许 `127.0.0.1:8000` 和 `localhost:8000` Origin，文件上传已禁用。

Chainlit 控制命令行参数，因此模型设置通过环境变量传入：

- `JAY_LLM_CONFIG`：默认 `configs/smoke.yaml`。
- `JAY_LLM_CHECKPOINT`：默认 `outputs/m1-smoke/run/checkpoints/step-000040.pt`。
- `JAY_LLM_DEVICE`：`auto`、`cuda`、`mps` 或 `cpu`，默认 `auto`。
- `JAY_LLM_MAX_NEW_TOKENS`：正整数，默认 `16`。
- `JAY_LLM_TEMPERATURE`：非负有限数，默认 `0.0`。
- `JAY_LLM_TOP_K`：可选正整数；默认不启用。

例如显式使用 MPS 并最多生成 12 token：

```bash
JAY_LLM_DEVICE=mps JAY_LLM_MAX_NEW_TOKENS=12 \
uv run --group ui chainlit run scripts/chat_app.py \
  --host 127.0.0.1 \
  --port 8000 \
  --headless
```

界面交互骨架改编自 Sebastian Raschka 的 `reasoning-from-scratch` Appendix G；来源和 Apache-2.0 许可见 `THIRD_PARTY_NOTICES.md`。

## Data policy

Only the tracked, local M1 fixture may be used in this phase. It is derived from user-provided technical handoff prose and is not approved as formal pretraining data. See `docs/data-policy.md`.
