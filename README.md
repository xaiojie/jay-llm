# Jay-LLM

Jay-LLM is an independent, educational decoder-only GPT project. Its weights are initialized randomly; it does not wrap a cloud API, fine-tune Qwen, or use a hidden Transformers model implementation.

The current scope covers M0/M1, the M1.5 localhost completion UI, and the M2 offline mixed-Chinese data pipeline plus a bounded 7M-parameter (`6,952,192`) MPS pretraining pilot. The formal `Jay-LLM-50M` pretraining run and instruction tuning remain deliberately deferred.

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
- `configs/m2-pilot-7m.yaml`: 6,952,192 parameters, 24K vocabulary, 128 context, 128 embedding, 4 layers, 4 heads, 256 optimizer steps, 20-minute hard ceiling.
- `configs/jay-llm-50m.yaml`: 24K vocabulary, 512 context, 512 embedding, 8 layers, 8 heads, independent output head. This config is not run in M0–M2.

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

## M2 reproducible workflow (offline corpus + 7M MPS pilot)

M2 uses seven manually downloaded offline files under `data/raw/m2/` (`263,986,609` bytes, strictly under the 300 MB budget) verified by `configs/m2-sources.yaml`. Project code performs no corpus downloads. Full measured evidence is recorded in `docs/m2-pilot-report.md`.

```bash
# 1. Offline source verification
uv run python scripts/verify_sources.py \
  --catalog configs/m2-sources.yaml \
  --output outputs/m2-pilot/manifests/source-verification.json

# 2. Streaming extraction, NFKC + OpenCC t2s normalization, exact dedup, and 90/5/5 split
uv run python scripts/prepare_corpus.py \
  --catalog configs/m2-sources.yaml \
  --output outputs/m2-pilot/corpus \
  --wikipedia-character-cap 12000000

# 3. Train-only 24K ByteLevel BPE tokenizer
uv run python scripts/train_tokenizer.py \
  --input outputs/m2-pilot/corpus/train.jsonl \
  --input-format jsonl \
  --expected-split train \
  --output outputs/m2-pilot/tokenizer \
  --vocab-size 24000

# 4. Stream uint16 token shards for train, validation, and test
uv run python scripts/pretokenize.py \
  --input outputs/m2-pilot/corpus/train.jsonl \
  --input-format jsonl \
  --expected-split train \
  --tokenizer outputs/m2-pilot/tokenizer/tokenizer.json \
  --output outputs/m2-pilot/data/train.bin \
  --split train \
  --min-length 200

uv run python scripts/pretokenize.py \
  --input outputs/m2-pilot/corpus/validation.jsonl \
  --input-format jsonl \
  --expected-split validation \
  --tokenizer outputs/m2-pilot/tokenizer/tokenizer.json \
  --output outputs/m2-pilot/data/validation.bin \
  --split validation \
  --min-length 200

uv run python scripts/pretokenize.py \
  --input outputs/m2-pilot/corpus/test.jsonl \
  --input-format jsonl \
  --expected-split test \
  --tokenizer outputs/m2-pilot/tokenizer/tokenizer.json \
  --output outputs/m2-pilot/data/test.bin \
  --split test \
  --min-length 200

# 5. Full-shape MPS resource probe
uv run python scripts/check_mps.py \
  --config configs/m2-pilot-7m.yaml \
  --full-shape \
  --optimizer-steps 2

# 6. Two-process bounded MPS training and resume (<=20 min ceiling per run)
uv run python scripts/train.py \
  --config configs/m2-pilot-7m.yaml \
  --device mps \
  --max-steps 64

uv run python scripts/train.py \
  --config configs/m2-pilot-7m.yaml \
  --device mps \
  --resume outputs/m2-pilot/run/checkpoints/step-000064.pt \
  --max-steps 256

# 7. Greedy generation from the final pilot checkpoint
uv run python scripts/generate.py \
  --config configs/m2-pilot-7m.yaml \
  --device mps \
  --checkpoint outputs/m2-pilot/run/checkpoints/step-000256.pt \
  --prompt '人工智能的发展' \
  --max-new-tokens 32
```

### Opt-in M2 local text completion UI (not chat)

The default Chainlit command above continues to load the M1 smoke checkpoint. To inspect the M2 7M pilot checkpoint in the same local text-completion interface (still stateless next-token continuation, **not** a chat model):

```bash
m2_final_checkpoint=$(find outputs/m2-pilot/run/checkpoints -maxdepth 1 -type f -name 'step-*.pt' | sort | tail -n 1)
JAY_LLM_CONFIG=configs/m2-pilot-7m.yaml \
JAY_LLM_CHECKPOINT="$m2_final_checkpoint" \
JAY_LLM_DEVICE=mps \
JAY_LLM_MAX_NEW_TOKENS=32 \
uv run --group ui chainlit run scripts/chat_app.py --host 127.0.0.1 --port 8000 --headless
```

In the measured Task 8 pilot run, the resolved final checkpoint filename is `outputs/m2-pilot/run/checkpoints/step-000256.pt` (`step=256`, `1,048,576` cumulative tokens).

## Data policy

M1 smoke tests use only the tracked local fixture under `tests/fixtures/`. M2 uses the seven audited offline sources listed in `configs/m2-sources.yaml` (raw and processed corpora remain local ignored artifacts). See `docs/data-policy.md` and `docs/m2-pilot-report.md`.
