# Jay-LLM M1.5 Local Completion UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a localhost-only Chainlit interface that streams continuations from the existing Jay-LLM M1 smoke checkpoint while clearly identifying it as a stateless completion demo rather than a chat model.

**Architecture:** Keep the native Jay-LLM model and checkpoint formats authoritative. Add a streaming iterator to the generation layer, a strict inference-only checkpoint/runtime loader, and a small pure-Python UI support module; the Chainlit script remains a thin event adapter derived from the upstream Appendix G interaction pattern.

**Tech Stack:** Python 3.12, PyTorch 2.9+, Hugging Face tokenizers, Chainlit 2.8+, pytest, Ruff, uv, Apple MPS, Playwright CLI.

## Global Constraints

- Work only in `/Volumes/Game/work/LLM大模型`; do not modify either reference repository.
- Do not download any model or dataset. New Python UI dependencies and all new artifacts must remain clearly below 1 GB.
- Do not start training. No command may configure or run training for more than 30 minutes.
- Keep the product label exactly `Jay-LLM M1.5 本地续写演示` and state that it has no model-side history or instruction-following ability.
- Reuse only the Chainlit event/streaming skeleton from `reasoning-from-scratch` commit `d7c1f90b28b206e2f67ab9da0259c7b958bd7715`; preserve its Apache-2.0 source attribution and mark the Jay-LLM adaptation.
- Bind the app only to `127.0.0.1`; do not add public or LAN deployment instructions.
- Follow red-green-refactor for every new Python behavior and keep existing CLI generation compatible.

---

### Task 1: Streaming Generation Primitive

**Files:**
- Modify: `tests/test_generation.py`
- Modify: `src/jay_llm/generation.py`

**Interfaces:**
- Consumes: existing `generate(model, input_ids, *, max_new_tokens, context_length, temperature=0.0, top_k=None, eos_id=None, generator=None) -> torch.Tensor`.
- Produces: `stream_generate(model, input_ids, *, max_new_tokens, context_length, temperature=0.0, top_k=None, eos_id=None, generator=None) -> Iterator[torch.Tensor]`, yielding one `[batch, 1]` tensor per generated token, including EOS before termination.
- Produces: the existing `generate` function implemented by concatenating tokens from `stream_generate` to the unchanged input tensor.

- [ ] **Step 1: Add failing streaming behavior tests**

Append focused tests that require the new iterator, verify EOS behavior, and verify model-mode restoration:

```python
from jay_llm.generation import generate, stream_generate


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
```

Extend the existing invalid-sampling parametrization so it consumes the `stream_generate` result with `list`, proving validation occurs when the generator is iterated.

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
uv run pytest tests/test_generation.py -q
```

Expected: collection fails because `stream_generate` does not exist.

- [ ] **Step 3: Implement the minimal iterator and delegate `generate` to it**

Use one validation helper and preserve the current sampling order:

```python
from collections.abc import Iterator


def stream_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> Iterator[torch.Tensor]:
    _validate_generation_inputs(
        input_ids,
        max_new_tokens=max_new_tokens,
        context_length=context_length,
        temperature=temperature,
        top_k=top_k,
    )
    generated = input_ids.clone()
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                next_token = _sample_next_token(
                    model(generated[:, -context_length:])[:, -1, :],
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                )
                generated = torch.cat((generated, next_token), dim=1)
                yield next_token
                if eos_id is not None and torch.all(next_token == eos_id).item():
                    return
    finally:
        model.train(was_training)
```

Keep `_sample_next_token` limited to the existing top-k, temperature, softmax, multinomial, and greedy logic. Update `generate` to start from `input_ids.clone()`, append each yielded token, and return the result.

- [ ] **Step 4: Run focused and full generation tests and verify GREEN**

Run:

```bash
uv run pytest tests/test_generation.py -q
```

Expected: every generation test passes with no warnings.

- [ ] **Step 5: Commit the streaming primitive**

```bash
git add src/jay_llm/generation.py tests/test_generation.py
git commit -m "feat: add streaming token generation"
```

---

### Task 2: Strict Inference Checkpoint and Runtime

**Files:**
- Create: `tests/test_checkpoint_inference.py`
- Create: `tests/test_inference.py`
- Modify: `src/jay_llm/checkpoint.py`
- Create: `src/jay_llm/inference.py`

**Interfaces:**
- Consumes: `ModelConfig`, `TrainingConfig`, `TrainState`, `GPTModel`, `load_experiment_config`, `select_device`, `load_tokenizer`.
- Produces: `load_inference_checkpoint(path, model, model_config, training_config, tokenizer_sha256, *, map_location="cpu") -> TrainState`.
- Produces: `PreparedPrompt(input_ids: torch.Tensor, original_token_count: int, truncated: bool)`.
- Produces: `InferenceRuntime(config, tokenizer, model, device, state)` with `prepare_prompt(text: str) -> PreparedPrompt`.
- Produces: `load_inference_runtime(config_path: Path, checkpoint_path: Path, requested_device: str = "auto") -> InferenceRuntime`.

- [ ] **Step 1: Add failing inference checkpoint tests**

Build a real temporary checkpoint using the small objects already used by `tests/test_checkpoint_resume.py`, then require model-only restoration without RNG mutation:

```python
def test_inference_checkpoint_loads_model_without_restoring_rng(tmp_path: Path) -> None:
    model, optimizer, scheduler = build_training_objects()
    take_one_update(model, optimizer, scheduler)
    state = TrainState(step=1, tokens_seen=4, micro_batches_seen=1, last_loss=1.0)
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
    expected_logits = model(FIXED_INPUT).detach().clone()

    random.seed(999)
    torch.manual_seed(999)
    restored_model = GPTModel(model_config())
    python_state = random.getstate()
    torch_state = torch.get_rng_state().clone()
    restored_state = load_inference_checkpoint(
        checkpoint_path,
        restored_model,
        model_config(),
        training_config(),
        TOKENIZER_SHA,
    )

    torch.testing.assert_close(restored_model(FIXED_INPUT), expected_logits)
    assert restored_state == state
    assert random.getstate() == python_state
    torch.testing.assert_close(torch.get_rng_state(), torch_state)
```

Add a second test that passes a mismatched tokenizer hash and asserts all destination model parameters remain unchanged.

- [ ] **Step 2: Run the inference checkpoint tests and verify RED**

Run:

```bash
uv run pytest tests/test_checkpoint_inference.py -q
```

Expected: collection fails because `load_inference_checkpoint` does not exist.

- [ ] **Step 3: Implement shared validated payload loading and inference restore**

Extract file loading from `load_checkpoint` without changing its public behavior:

```python
def _load_validated_payload(
    path: Path,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
    *,
    map_location: str | torch.device,
) -> dict[str, Any]:
    _validate_tokenizer_sha256(tokenizer_sha256)
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = torch.load(source, map_location=map_location, weights_only=False)
    return _validated_payload(payload, model_config, training_config, tokenizer_sha256)


def load_inference_checkpoint(
    path: Path,
    model: nn.Module,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str,
    *,
    map_location: str | torch.device = "cpu",
) -> TrainState:
    payload = _load_validated_payload(
        path,
        model_config,
        training_config,
        tokenizer_sha256,
        map_location=map_location,
    )
    restored_state = TrainState(**payload["train_state"])
    model.load_state_dict(payload["model_state"], strict=True)
    return restored_state
```

Call the same helper from the existing training `load_checkpoint`, then restore optimizer, scheduler, and RNG exactly as before.

- [ ] **Step 4: Verify checkpoint GREEN and training-resume compatibility**

Run:

```bash
uv run pytest tests/test_checkpoint_inference.py tests/test_checkpoint_resume.py -q
```

Expected: inference and full-resume tests pass.

- [ ] **Step 5: Add failing inference runtime tests**

Create a real ByteLevel tokenizer and tiny checkpoint in a temporary project layout. Require runtime metadata, BOS fallback, and left truncation:

```python
def test_runtime_prepares_empty_and_truncated_prompts(runtime: InferenceRuntime) -> None:
    empty = runtime.prepare_prompt("   ")
    assert empty.input_ids.tolist() == [[SPECIAL_TOKEN_IDS["<|bos|>"]]]
    assert empty.original_token_count == 0
    assert not empty.truncated

    long_prompt = runtime.prepare_prompt("Jay-LLM " * 20)
    assert long_prompt.original_token_count > runtime.config.model.context_length
    assert long_prompt.input_ids.shape == (1, runtime.config.model.context_length)
    assert long_prompt.truncated
    assert long_prompt.input_ids.device == runtime.device
```

Also require `load_inference_runtime` to return the saved checkpoint step and reject tokenizer/model vocabulary mismatches.

- [ ] **Step 6: Run the runtime tests and verify RED**

Run:

```bash
uv run pytest tests/test_inference.py -q
```

Expected: collection fails because `jay_llm.inference` does not exist.

- [ ] **Step 7: Implement `InferenceRuntime` and its loader**

Use frozen dataclasses and strict artifact validation:

```python
@dataclass(frozen=True, slots=True)
class PreparedPrompt:
    input_ids: torch.Tensor
    original_token_count: int
    truncated: bool


@dataclass(slots=True)
class InferenceRuntime:
    config: ExperimentConfig
    tokenizer: Tokenizer
    model: GPTModel
    device: torch.device
    state: TrainState

    def prepare_prompt(self, text: str) -> PreparedPrompt:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        original_count = len(token_ids)
        if not token_ids:
            token_ids = [SPECIAL_TOKEN_IDS["<|bos|>"]]
        truncated = len(token_ids) > self.config.model.context_length
        token_ids = token_ids[-self.config.model.context_length :]
        return PreparedPrompt(
            input_ids=torch.tensor([token_ids], dtype=torch.long, device=self.device),
            original_token_count=original_count,
            truncated=truncated,
        )
```

`load_inference_runtime` must resolve the tokenizer under `config.tokenizer_dir`, hash it, compare vocabulary size, build the model on the selected device, and call `load_inference_checkpoint` with the config and tokenizer hash.

- [ ] **Step 8: Verify runtime GREEN and commit**

Run:

```bash
uv run pytest tests/test_checkpoint_inference.py tests/test_checkpoint_resume.py tests/test_inference.py -q
```

Expected: all selected tests pass.

```bash
git add src/jay_llm/checkpoint.py src/jay_llm/inference.py \
  tests/test_checkpoint_inference.py tests/test_inference.py
git commit -m "feat: add strict inference runtime"
```

---

### Task 3: Completion UI Support and Chainlit Adapter

**Files:**
- Modify: `pyproject.toml`
- Modify mechanically: `uv.lock`
- Create: `tests/test_completion_ui.py`
- Create: `src/jay_llm/completion_ui.py`
- Create: `scripts/chat_app.py`

**Interfaces:**
- Consumes: `InferenceRuntime`, `PreparedPrompt`, `stream_generate`, `SPECIAL_TOKEN_IDS`.
- Produces: `CompletionSettings.from_env(env, *, project_root) -> CompletionSettings`.
- Produces: `BufferedTokenDecoder.push(token_id: int) -> str` and `flush() -> str`.
- Produces: `build_intro(runtime, settings) -> str`.
- Produces: Chainlit `on_chat_start` and `on_message` handlers backed by one global runtime and one `asyncio.Lock`.

- [ ] **Step 1: Add the UI dependency and lock it without installing a model**

Add:

```toml
[dependency-groups]
dev = [
  "pytest>=8.3,<10",
  "ruff>=0.12,<1",
]
ui = [
  "chainlit>=2.8.3,<3",
]
```

Run:

```bash
uv lock
uv sync --group dev --group ui
```

Inspect the command output and filesystem delta; abort if dependency work approaches 1 GB or attempts a model/data download.

- [ ] **Step 2: Add failing settings and Unicode-buffer tests**

Require default paths relative to the project root, strict numeric validation, optional top-k, and buffering across invalid partial Unicode. Build the tokenizer fixture with `vocab_size=260` so the UTF-8 bytes for `中` remain separate tokens:

```python
def test_completion_settings_defaults(project_root: Path) -> None:
    settings = CompletionSettings.from_env({}, project_root=project_root)

    assert settings.config_path == project_root / "configs/smoke.yaml"
    assert settings.checkpoint_path == (
        project_root / "outputs/m1-smoke/run/checkpoints/step-000040.pt"
    )
    assert settings.requested_device == "auto"
    assert settings.max_new_tokens == 16
    assert settings.temperature == 0.0
    assert settings.top_k is None


def test_buffered_decoder_waits_for_complete_unicode(tokenizer) -> None:
    token_ids = tokenizer.encode("中", add_special_tokens=False).ids
    decoder = BufferedTokenDecoder(tokenizer)
    pieces = [decoder.push(token_id) for token_id in token_ids]

    assert "\ufffd" not in "".join(pieces)
    assert "".join(pieces) + decoder.flush() == "中"
```

Parametrize invalid `JAY_LLM_MAX_NEW_TOKENS`, `JAY_LLM_TEMPERATURE`, `JAY_LLM_TOP_K`, and `JAY_LLM_DEVICE` values with the exact environment variable expected in the error message.

- [ ] **Step 3: Run the UI support tests and verify RED**

Run:

```bash
uv run --group ui pytest tests/test_completion_ui.py -q
```

Expected: collection fails because `jay_llm.completion_ui` does not exist.

- [ ] **Step 4: Implement settings, buffered decoding, and intro copy**

Use a frozen settings dataclass:

```python
@dataclass(frozen=True, slots=True)
class CompletionSettings:
    config_path: Path
    checkpoint_path: Path
    requested_device: str
    max_new_tokens: int
    temperature: float
    top_k: int | None

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str],
        *,
        project_root: Path,
    ) -> CompletionSettings:
        root = Path(project_root).resolve()
        config_path = _resolve_env_path(
            env.get("JAY_LLM_CONFIG", "configs/smoke.yaml"),
            project_root=root,
        )
        checkpoint_path = _resolve_env_path(
            env.get(
                "JAY_LLM_CHECKPOINT",
                "outputs/m1-smoke/run/checkpoints/step-000040.pt",
            ),
            project_root=root,
        )
        requested_device = env.get("JAY_LLM_DEVICE", "auto")
        if requested_device not in {"auto", "cuda", "mps", "cpu"}:
            raise ValueError("JAY_LLM_DEVICE must be one of auto, cuda, mps, cpu")
        max_new_tokens = _parse_positive_int(
            env.get("JAY_LLM_MAX_NEW_TOKENS", "16"),
            name="JAY_LLM_MAX_NEW_TOKENS",
        )
        temperature = _parse_non_negative_float(
            env.get("JAY_LLM_TEMPERATURE", "0.0"),
            name="JAY_LLM_TEMPERATURE",
        )
        raw_top_k = env.get("JAY_LLM_TOP_K")
        top_k = None
        if raw_top_k is not None and raw_top_k != "":
            top_k = _parse_positive_int(raw_top_k, name="JAY_LLM_TOP_K")
        return cls(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            requested_device=requested_device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
```

The implementation must resolve relative paths under `project_root`, accept only `auto|cuda|mps|cpu`, require positive max-new-tokens and top-k, and require non-negative temperature. `BufferedTokenDecoder` holds pending IDs, decodes them with `skip_special_tokens=True`, and emits only when the decoded text has no `\ufffd`; `flush` discards an incomplete replacement sequence rather than displaying corruption.

`build_intro` must include the exact product name, `runtime.device.type`, `runtime.state.step`, `runtime.config.model.context_length`, stateless processing, and the statement that this is not a chat model.

- [ ] **Step 5: Verify UI support GREEN**

Run:

```bash
uv run --group ui pytest tests/test_completion_ui.py -q
```

Expected: all UI support tests pass.

- [ ] **Step 6: Create the thin Chainlit application**

Start the file with the upstream Apache attribution and modification notice, then load settings/runtime once:

```python
# Copyright (c) Sebastian Raschka under Apache License 2.0.
# Chainlit interaction pattern adapted from reasoning-from-scratch Appendix G.
# Modified for Jay-LLM: native checkpoint loading, bounded continuation, and Unicode-safe output.

import asyncio
import os
from pathlib import Path

import chainlit

from jay_llm.completion_ui import BufferedTokenDecoder, CompletionSettings, build_intro
from jay_llm.generation import stream_generate
from jay_llm.inference import load_inference_runtime
from jay_llm.tokenizer import SPECIAL_TOKEN_IDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETTINGS = CompletionSettings.from_env(os.environ, project_root=PROJECT_ROOT)
RUNTIME = load_inference_runtime(
    SETTINGS.config_path,
    SETTINGS.checkpoint_path,
    requested_device=SETTINGS.requested_device,
)
INFERENCE_LOCK = asyncio.Lock()
```

The start handler sends `build_intro`. The message handler calls `RUNTIME.prepare_prompt(message.content)`, reports truncation in a separate message, creates an empty assistant message, and serializes generation under `INFERENCE_LOCK`. It filters EOS, pushes each ID through `BufferedTokenDecoder`, streams non-empty chunks, flushes once, and replaces an empty completion with `模型未产生可见续写（可能立即生成了 EOS）。`. Catch generation exceptions only around the per-message operation and present `本地推理失败：<exception>` without a traceback in the assistant bubble.

- [ ] **Step 7: Smoke-import the Chainlit app and commit**

Run:

```bash
uv run --group ui python -c "import runpy; runpy.run_path('scripts/chat_app.py')"
```

Expected: the existing step-40 checkpoint loads successfully and the process exits without starting a server.

```bash
git add pyproject.toml uv.lock src/jay_llm/completion_ui.py \
  scripts/chat_app.py tests/test_completion_ui.py
git commit -m "feat: add Chainlit completion interface"
```

---

### Task 4: User Documentation and End-to-End Verification

**Files:**
- Create: `chainlit.md`
- Modify: `README.md`
- Use but do not commit: `output/playwright/`

**Interfaces:**
- Consumes: the `ui` dependency group and `scripts/chat_app.py`.
- Produces: exact install/start/stop instructions and a browser-verified localhost workflow.

- [ ] **Step 1: Add the Chainlit landing copy**

Write `chainlit.md` with the title `Jay-LLM M1.5 本地续写演示`, recommend the short prompt `Jay-LLM 是`, and state that facts, instruction following, and multi-turn memory are unavailable until later training phases.

- [ ] **Step 2: Document installation and localhost startup**

Add a README section containing:

```bash
uv sync --group dev --group ui

uv run --group ui chainlit run scripts/chat_app.py \
  --host 127.0.0.1 \
  --port 8000 \
  --headless
```

Document `http://127.0.0.1:8000`, `Ctrl+C` shutdown, all six environment variables, 32-token truncation, stateless prompts, and the explicit distinction between a completion UI and a chat model.

- [ ] **Step 3: Run fresh automated verification**

Run:

```bash
uv run --group ui pytest
uv run --group ui ruff check .
uv run --group ui python -m compileall src scripts tests
uv run python scripts/generate.py \
  --config configs/smoke.yaml \
  --device mps \
  --checkpoint outputs/m1-smoke/run/checkpoints/step-000040.pt \
  --prompt 'Jay-LLM 是' \
  --max-new-tokens 16 \
  --temperature 0
```

Expected: the complete test suite, Ruff, and compileall exit zero; the CLI reports checkpoint step 40 on MPS and emits decodable JSON.

- [ ] **Step 4: Start the localhost app and verify with Playwright CLI**

First confirm the required browser wrapper prerequisite:

```bash
command -v npx >/dev/null 2>&1
```

Start the app in a persistent terminal with the documented command. Then use `/Users/jay/.codex/skills/playwright/scripts/playwright_cli.sh` to:

1. Open `http://127.0.0.1:8000` in a headed browser.
2. Snapshot the page and confirm the title, limitation copy, and input control.
3. Enter `Jay-LLM 是` and submit.
4. Snapshot again and confirm a visible continuation or the explicit EOS message.
5. Save a screenshot under `output/playwright/` for visual inspection of Chinese text, spacing, message bubbles, and input layout.

- [ ] **Step 5: Measure resource delta and inspect the final diff**

Run:

```bash
du -sh .venv outputs output 2>/dev/null
git diff --check
git status --short
git diff --stat 794a95d..HEAD
```

Confirm no model/data file was downloaded, no unexpected file approaches 1 GB, and only the planned project files plus ignored Playwright evidence exist.

- [ ] **Step 6: Commit docs after all evidence is fresh**

```bash
git add README.md chainlit.md
git commit -m "docs: explain the local completion UI"
```

Re-run `git status --short --branch` and leave the verified Chainlit server available at `http://127.0.0.1:8000` for the user.
