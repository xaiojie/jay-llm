# Jay-LLM M0/M1 Minimal Training Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify an isolated Python 3.12 project that trains a temporary ByteLevel BPE tokenizer and a tiny random-weight decoder-only GPT on Apple MPS, then saves, exits, resumes, and generates text.

**Architecture:** A small installable `src/jay_llm` package separates configuration, device selection, tokenization, memory-mapped token data, GPT modules, generation, learning-rate scheduling, checkpoint state, and training. Thin scripts compose these units into an artifact-producing M1 workflow; all behavior is specified by tests before production code.

**Tech Stack:** Python 3.12, uv, PyTorch 2.9+, Hugging Face tokenizers, NumPy memmap, PyYAML, pytest, Ruff.

## Global Constraints

- Work only in `/Volumes/Game/work/LLM大模型`; the reference repository is read-only.
- Do not download any corpus or more than 1 GB total.
- Do not start a training command configured for more than 30 minutes; the M1 smoke limit is exactly 5 minutes.
- Use random initialization and native PyTorch model code; do not use Transformers model implementations or cloud APIs.
- Device order is exactly CUDA → Apple MPS → CPU; an explicitly requested unavailable device is an error.
- M1 uses float32 only.
- Formal config is exactly: vocab 24,000, context 512, embedding 512, 8 layers, 8 heads, FFN 2,048, dropout 0.1, no QKV bias, learned absolute positions, pre-norm, GELU, and unbound output head.
- Formal parameter count must equal `50,045,952` and remain within 45M-55M.
- Special Token IDs are exactly `<|pad|>`=0, `<|unk|>`=1, `<|bos|>`=2, `<|eos|>`=3.
- Large corpora, token shards, logs, model weights, and checkpoints stay out of Git.
- Every completion claim requires a fresh command result.

---

### Task 1: Environment, project metadata, configuration, and device selection

**Files:**
- Create: `.python-version`
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `docs/data-policy.md`
- Create: `docs/m0-environment.md`
- Create: `configs/smoke.yaml`
- Create: `configs/jay-llm-50m.yaml`
- Create: `src/jay_llm/__init__.py`
- Create: `src/jay_llm/config.py`
- Create: `src/jay_llm/device.py`
- Test: `tests/test_config.py`
- Test: `tests/test_device.py`

**Interfaces:**
- Consumes: the frozen YAML field names in the design spec.
- Produces: `ModelConfig`, `TrainingConfig`, `ExperimentConfig`, `load_experiment_config(path)`, and `select_device(requested)`.

- [ ] **Step 1: Install uv without touching system Python and record the exact executable**

Run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
/Users/jay/.local/bin/uv --version
```

Expected: the second command prints a uv version; the standalone binary is installed without modifying the uv-managed Python or shell configuration, and the total download is far below 1 GB.

- [ ] **Step 2: Write failing configuration and device tests**

```python
from pathlib import Path
import pytest
import torch
from jay_llm.config import ModelConfig, load_experiment_config
from jay_llm.device import select_device


def test_formal_config_has_frozen_values():
    cfg = load_experiment_config(Path("configs/jay-llm-50m.yaml"))
    assert cfg.model == ModelConfig(
        vocab_size=24_000,
        context_length=512,
        embedding_dim=512,
        num_layers=8,
        num_heads=8,
        ffn_hidden_dim=2_048,
        dropout=0.1,
        qkv_bias=False,
        tie_input_output_embeddings=False,
    )


def test_model_config_rejects_indivisible_head_dimension():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(vocab_size=64, context_length=8, embedding_dim=30,
                    num_layers=1, num_heads=8, ffn_hidden_dim=60,
                    dropout=0.0, qkv_bias=False,
                    tie_input_output_embeddings=False)


def test_explicit_unavailable_device_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="mps"):
        select_device("mps")
```

- [ ] **Step 3: Bootstrap project files and sync the isolated environment**

Write `.python-version` as `3.12`, define the dependencies and `src` package in `pyproject.toml`, and set `requires-python = ">=3.12,<3.13"`. Write the two frozen YAML files, data policy, M0 report, README commands, and ignore rules for `.venv`, caches, `data/raw/*`, `data/processed/*`, `outputs/*`, `*.bin`, `*.pt`, `*.pth`, and `*.jsonl` while preserving `.gitkeep` files.

Run:

```bash
/Users/jay/.local/bin/uv sync --group dev
uv run python --version
uv run python -c 'import torch; print(torch.__version__)'
```

Expected: Python 3.12 and PyTorch 2.9 or newer come from `.venv`.

- [ ] **Step 4: Verify RED**

Run:

```bash
uv run pytest tests/test_config.py tests/test_device.py -q
```

Expected: collection fails because `jay_llm.config` and `jay_llm.device` do not exist.

- [ ] **Step 5: Implement validated dataclasses and device selection**

Implement these exact public signatures:

```python
@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context_length: int
    embedding_dim: int
    num_layers: int
    num_heads: int
    ffn_hidden_dim: int
    dropout: float
    qkv_bias: bool
    tie_input_output_embeddings: bool


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float
    min_lr_ratio: float
    warmup_ratio: float
    weight_decay: float
    betas: tuple[float, float]
    gradient_clip_norm: float
    micro_batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    max_runtime_minutes: float
    seed: int
    checkpoint_interval: int


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
    training: TrainingConfig
    tokenizer_dir: Path
    train_manifest: Path
    output_dir: Path
    prompt: str


def load_experiment_config(path: Path) -> ExperimentConfig:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ExperimentConfig.from_mapping(raw, base_dir=path.parent)


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = ("cuda" if torch.cuda.is_available()
                     else "mps" if torch.backends.mps.is_available()
                     else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda device is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested mps device is unavailable")
    if requested not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"unknown device: {requested}")
    return torch.device(requested)
```

Validation rejects non-positive dimensions, invalid dropout, head indivisibility, vocab above 65,535, invalid runtime, and values above the 30-minute safety ceiling. `select_device("auto")` implements CUDA, then MPS, then CPU.

- [ ] **Step 6: Verify GREEN and commit**

Run:

```bash
uv run pytest tests/test_config.py tests/test_device.py -q
uv run ruff check src/jay_llm/config.py src/jay_llm/device.py tests/test_config.py tests/test_device.py
git add .python-version .gitignore pyproject.toml uv.lock README.md configs docs/data-policy.md docs/m0-environment.md src/jay_llm tests/test_config.py tests/test_device.py
git commit -m "chore: bootstrap Jay-LLM M0 environment"
```

Expected: tests and Ruff exit 0 before the commit.

### Task 2: Temporary ByteLevel BPE tokenizer

**Files:**
- Create: `src/jay_llm/tokenizer.py`
- Create: `scripts/train_tokenizer.py`
- Create: `tests/fixtures/m1_smoke.txt`
- Create: `tests/fixtures/m1_smoke.source.json`
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Consumes: UTF-8 fixture paths and the four frozen special tokens.
- Produces: `train_tokenizer(paths, output_dir, vocab_size) -> TokenizerMetadata`, `load_tokenizer(path)`, `encode_document(tokenizer, text) -> list[int]`, and tokenizer JSON/metadata files.

- [ ] **Step 1: Write failing behavior tests**

```python
def test_tokenizer_round_trips_chinese_english_and_special_tokens(tmp_path):
    metadata = train_tokenizer([FIXTURE], tmp_path, vocab_size=512)
    tokenizer = load_tokenizer(tmp_path / "tokenizer.json")
    text = "你好，Jay-LLM! Hello."
    ids = tokenizer.encode(text).ids
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    assert metadata.special_token_ids == {
        "<|pad|>": 0, "<|unk|>": 1, "<|bos|>": 2, "<|eos|>": 3
    }
    assert metadata.unk_count == 0


def test_encode_document_appends_one_eos(tmp_path):
    train_tokenizer([FIXTURE], tmp_path, vocab_size=512)
    tokenizer = load_tokenizer(tmp_path / "tokenizer.json")
    ids = encode_document(tokenizer, "中文测试")
    assert ids[-1] == 3
    assert ids.count(3) == 1
```

The production mutation caught is removal of ByteLevel fallback, reordering special tokens, or omission of the document EOS.

- [ ] **Step 2: Verify RED**

Run `uv run pytest tests/test_tokenizer.py -q`.

Expected: import failure for `jay_llm.tokenizer`.

- [ ] **Step 3: Implement tokenizer training and metadata**

Use `BPE(unk_token="<|unk|>", byte_fallback=True)`, `ByteLevel(add_prefix_space=False)`, `ByteLevel()` decoder, and `BpeTrainer` with `initial_alphabet=ByteLevel.alphabet()` and the four special tokens in frozen order. Serialize `tokenizer.json` and `metadata.json`; compute SHA-256 from the serialized tokenizer bytes and calculate literal corpus/token counts.

- [ ] **Step 4: Verify GREEN and CLI behavior**

Run:

```bash
uv run pytest tests/test_tokenizer.py -q
uv run python scripts/train_tokenizer.py --input tests/fixtures/m1_smoke.txt --output outputs/m1-smoke/tokenizer --vocab-size 512
uv run python -c 'import json; print(json.load(open("outputs/m1-smoke/tokenizer/metadata.json"))["special_token_ids"])'
```

Expected: tests pass and CLI prints the four exact IDs.

- [ ] **Step 5: Commit**

```bash
git add src/jay_llm/tokenizer.py scripts/train_tokenizer.py tests/fixtures tests/test_tokenizer.py
git commit -m "feat: train temporary Jay-LLM BPE tokenizer"
```

### Task 3: Deterministic cleaning and memory-mapped token shards

**Files:**
- Create: `src/jay_llm/data.py`
- Create: `scripts/pretokenize.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: tokenizer JSON, UTF-8 documents, split name, context length, stride.
- Produces: `normalize_documents`, `split_name`, `write_token_shard`, `TokenShardManifest`, and `TokenWindowDataset`.

- [ ] **Step 1: Write failing data contract tests**

```python
def test_normalize_filters_empty_nfkc_and_exact_duplicates():
    assert normalize_documents(["  ＡＢＣ  ", "", "ABC", "不同文档"]) == ["ABC", "不同文档"]


def test_hash_split_is_stable():
    first = split_name("同一篇文档")
    assert first in {"train", "validation", "test"}
    assert split_name("同一篇文档") == first


def test_memmap_window_is_shifted_by_one(tmp_path, trained_tokenizer):
    manifest = write_token_shard(["天地玄黄，宇宙洪荒。"], trained_tokenizer,
                                 tmp_path / "train.bin", split="train")
    dataset = TokenWindowDataset(manifest.path, context_length=4, stride=4)
    inputs, targets = dataset[0]
    assert inputs.tolist()[1:] == targets.tolist()[:-1]
    assert inputs.dtype == torch.long
```

The mutations caught are skipping NFKC, deduplicating before normalization, unstable split salt, loading all windows eagerly, or using unshifted labels.

- [ ] **Step 2: Verify RED**

Run `uv run pytest tests/test_data.py -q` and confirm import failure for `jay_llm.data`.

- [ ] **Step 3: Implement shard writing and memmap reads**

Write token IDs using `np.asarray(ids, dtype="<u2").tofile(path)`. Manifest JSON includes schema version, relative shard name, little-endian `uint16`, token count, byte count, document count, normalized character count, source SHA-256, tokenizer SHA-256, split, and EOS ID. `TokenWindowDataset` validates `stat().st_size == token_count * 2` and copies only the requested `context_length + 1` slice to `torch.long`.

- [ ] **Step 4: Verify GREEN and artifact behavior**

Run:

```bash
uv run pytest tests/test_data.py -q
uv run python scripts/pretokenize.py --input tests/fixtures/m1_smoke.txt --tokenizer outputs/m1-smoke/tokenizer/tokenizer.json --output outputs/m1-smoke/data/train.bin --split train
du -h outputs/m1-smoke/data/train.bin outputs/m1-smoke/data/train.manifest.json
```

Expected: tests pass and both artifacts are measured in KiB, not GiB.

- [ ] **Step 5: Commit**

```bash
git add src/jay_llm/data.py scripts/pretokenize.py tests/test_data.py
git commit -m "feat: add memory-mapped token shard pipeline"
```

### Task 4: Native PyTorch causal GPT and loss

**Files:**
- Create: `src/jay_llm/model.py`
- Test: `tests/test_attention.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `ModelConfig`, integer input IDs shaped `[batch, time]`.
- Produces: `CausalSelfAttention`, `TransformerBlock`, `GPTModel`, `language_model_loss`, and `count_parameters`.

- [ ] **Step 1: Write failing causal, shape, gradient, and count tests**

```python
def test_future_tokens_do_not_change_past_logits():
    torch.manual_seed(123)
    model = GPTModel(tiny_model_config(dropout=0.0)).eval()
    left = torch.tensor([[4, 5, 6, 7]])
    changed_future = torch.tensor([[4, 5, 19, 23]])
    with torch.no_grad():
        a = model(left)
        b = model(changed_future)
    torch.testing.assert_close(a[:, :2], b[:, :2], rtol=0, atol=1e-6)


def test_tiny_forward_backward_has_finite_gradients():
    model = GPTModel(tiny_model_config())
    inputs = torch.randint(0, 32, (2, 8))
    targets = torch.randint(0, 32, (2, 8))
    loss = language_model_loss(model(inputs), targets, ignore_index=0)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_language_model_loss_ignores_padding_targets():
    logits = torch.tensor([[[3.0, 0.0], [0.0, 3.0]]])
    with_padding = language_model_loss(logits, torch.tensor([[0, 1]]), ignore_index=0)
    final_position_only = F.cross_entropy(logits[:, 1], torch.tensor([1]))
    assert with_padding == pytest.approx(final_position_only)


def test_formal_model_parameter_count_is_frozen():
    model = GPTModel(load_experiment_config(Path("configs/jay-llm-50m.yaml")).model)
    assert count_parameters(model) == 50_045_952
    assert 45_000_000 <= count_parameters(model) <= 55_000_000
```

The causal test fails if the mask is removed or reversed; the count test fails if embeddings are tied or biases/hidden sizes drift.

- [ ] **Step 2: Verify RED**

Run `uv run pytest tests/test_attention.py tests/test_model.py -q` and confirm missing model symbols.

- [ ] **Step 3: Implement the minimum explicit GPT**

Implement separate Q/K/V linear projections, an upper-triangular boolean buffer, scaled attention, output projection, `nn.LayerNorm`, `nn.GELU(approximate="tanh")`, pre-norm residual blocks, learned positions, and independent output head. Reject sequences longer than the configured context before indexing positions.

- [ ] **Step 4: Verify GREEN and commit**

```bash
uv run pytest tests/test_attention.py tests/test_model.py -q
uv run ruff check src/jay_llm/model.py tests/test_attention.py tests/test_model.py
git add src/jay_llm/model.py tests/test_attention.py tests/test_model.py
git commit -m "feat: implement native causal GPT"
```

### Task 5: Warmup/cosine schedule and generation

**Files:**
- Create: `src/jay_llm/schedule.py`
- Create: `src/jay_llm/generation.py`
- Test: `tests/test_schedule.py`
- Test: `tests/test_generation.py`

**Interfaces:**
- Consumes: optimizer, total/warmup steps, logits-producing GPT, sampling parameters.
- Produces: `WarmupCosineScheduler`, `generate`, and reproducible greedy/top-k sampling.

- [ ] **Step 1: Write failing schedule and generation tests**

```python
def test_schedule_hits_warmup_peak_and_cosine_floor():
    optimizer = AdamW([torch.nn.Parameter(torch.ones(()))], lr=1.0)
    scheduler = WarmupCosineScheduler(optimizer, total_steps=10, warmup_steps=2,
                                      peak_lr=1.0, min_lr=0.1)
    values = [scheduler.step() for _ in range(10)]
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.1)


def test_greedy_generation_stops_at_eos():
    model = NextTokenModel([5, 3, 9])
    result = generate(model, torch.tensor([[2]]), max_new_tokens=5,
                      context_length=8, temperature=0.0, eos_id=3)
    assert result.tolist() == [[2, 5, 3]]
```

- [ ] **Step 2: Verify RED**

Run `uv run pytest tests/test_schedule.py tests/test_generation.py -q`.

- [ ] **Step 3: Implement schedule and generation**

`WarmupCosineScheduler.step()` advances one zero-based update, sets every optimizer group LR, returns that LR, and persists `current_step`. `generate` crops the left context, applies optional top-k, subtracts the row max before softmax, samples only when temperature is positive, appends IDs, and stops once the batch-one EOS is appended.

- [ ] **Step 4: Verify GREEN and commit**

```bash
uv run pytest tests/test_schedule.py tests/test_generation.py -q
git add src/jay_llm/schedule.py src/jay_llm/generation.py tests/test_schedule.py tests/test_generation.py
git commit -m "feat: add schedule and text generation"
```

### Task 6: Complete atomic checkpoint state

**Files:**
- Create: `src/jay_llm/checkpoint.py`
- Test: `tests/test_checkpoint_resume.py`

**Interfaces:**
- Consumes: model, optimizer, scheduler, `TrainState`, frozen configs, tokenizer SHA-256.
- Produces: `TrainState`, `save_checkpoint`, and `load_checkpoint` with exact state restoration.

- [ ] **Step 1: Write the failing restore test**

```python
def test_checkpoint_restores_outputs_optimizer_scheduler_step_tokens_and_rng(tmp_path):
    torch.manual_seed(123)
    model, optimizer, scheduler = build_training_objects()
    state = TrainState(step=3, tokens_seen=384, micro_batches_seen=6)
    expected_logits = model(FIXED_INPUT).detach().clone()
    save_checkpoint(tmp_path / "step-000003.pt", model, optimizer, scheduler,
                    state, MODEL_CONFIG, TRAINING_CONFIG, "tokenizer-sha")

    restored_model, restored_optimizer, restored_scheduler = build_training_objects()
    restored = load_checkpoint(tmp_path / "step-000003.pt", restored_model,
                               restored_optimizer, restored_scheduler,
                               MODEL_CONFIG, TRAINING_CONFIG, "tokenizer-sha")
    torch.testing.assert_close(restored_model(FIXED_INPUT), expected_logits)
    assert restored == state
    assert restored_scheduler.state_dict() == scheduler.state_dict()
```

Add a second test that passes a different tokenizer SHA and expects `ValueError("tokenizer")`.

- [ ] **Step 2: Verify RED**

Run `uv run pytest tests/test_checkpoint_resume.py -q` and confirm missing checkpoint symbols.

- [ ] **Step 3: Implement atomic save and strict load**

Capture Python `random`, `torch.get_rng_state()`, CUDA RNG list when available, and MPS RNG state when available. Save to a named temporary file in the destination directory, `fsync`, then `os.replace`. Load this trusted local artifact with `weights_only=False`, validate schema/config/tokenizer before mutating objects, restore all state, then restore RNG last.

- [ ] **Step 4: Verify GREEN and commit**

```bash
uv run pytest tests/test_checkpoint_resume.py -q
git add src/jay_llm/checkpoint.py tests/test_checkpoint_resume.py
git commit -m "feat: save and restore complete training state"
```

### Task 7: Trainer, JSONL metrics, overfit, and uninterrupted-equivalence test

**Files:**
- Create: `src/jay_llm/train.py`
- Test: `tests/test_overfit.py`
- Extend: `tests/test_checkpoint_resume.py`

**Interfaces:**
- Consumes: model, deterministic DataLoader, configs, device, tokenizer SHA, optional resume checkpoint.
- Produces: `TrainState`, `train_steps`, JSONL metrics, periodic checkpoints, and `evaluate_loss`.

- [ ] **Step 1: Write failing overfit and branch-equivalence tests**

```python
def test_single_batch_loss_drops_by_at_least_half(tmp_path):
    result = run_tiny_training(tmp_path, max_steps=40, overfit_single_batch=True)
    assert result.final_loss < result.initial_loss * 0.5
    assert result.state.step == 40


def test_resume_matches_uninterrupted_next_updates(tmp_path):
    uninterrupted = run_branch(seed=123, first_steps=4, next_steps=2)
    resumed = run_branch(seed=123, first_steps=4, next_steps=2,
                         exit_and_resume=True, directory=tmp_path)
    assert resumed.state == uninterrupted.state
    assert resumed.losses == pytest.approx(uninterrupted.losses, rel=0, abs=1e-7)
    for expected, actual in zip(uninterrupted.parameters, resumed.parameters, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


def test_metrics_record_required_training_fields(tmp_path):
    result = run_tiny_training(tmp_path, max_steps=2, overfit_single_batch=True)
    rows = [json.loads(line) for line in result.metrics_path.read_text().splitlines()]
    assert set(rows[-1]) >= {
        "step", "train_loss", "perplexity", "tokens_per_second",
        "tokens_seen", "learning_rate", "elapsed_seconds"
    }
```

The mutations caught are resetting optimizer/scheduler, losing the data cursor, changing RNG, incrementing step before save, or writing incomplete metrics.

- [ ] **Step 2: Verify RED**

Run `uv run pytest tests/test_overfit.py tests/test_checkpoint_resume.py -q`.

- [ ] **Step 3: Implement deterministic training**

At each optimizer update: set LR, zero gradients, consume exactly `gradient_accumulation_steps` batches, scale each loss before backward, reject non-finite values, clip gradients, step optimizer, increment state, append a flushed JSON object, and checkpoint only at optimizer boundaries. Restore the deterministic sequential data cursor from `micro_batches_seen`. Enforce the configured wall-clock ceiling before starting each update.

- [ ] **Step 4: Verify GREEN and commit**

```bash
uv run pytest tests/test_overfit.py tests/test_checkpoint_resume.py -q
git add src/jay_llm/train.py tests/test_overfit.py tests/test_checkpoint_resume.py
git commit -m "feat: train and resume tiny GPT deterministically"
```

### Task 8: Thin CLIs and explicit MPS smoke

**Files:**
- Create: `scripts/train.py`
- Create: `scripts/generate.py`
- Create: `scripts/check_mps.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: YAML config, tokenizer and shard artifacts, device override, resume path.
- Produces: machine-readable summaries, checkpoints, metrics, generated sample, and nonzero exit on unavailable MPS.

- [ ] **Step 1: Write failing CLI help and safety tests**

```python
@pytest.mark.parametrize("script", ["train.py", "generate.py", "check_mps.py"])
def test_cli_help_exits_zero(script):
    result = subprocess.run([sys.executable, f"scripts/{script}", "--help"],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_config_rejects_training_over_thirty_minutes(tmp_path):
    path = write_config(tmp_path, max_runtime_minutes=30.01)
    with pytest.raises(ValueError, match="30"):
        load_experiment_config(path)
```

- [ ] **Step 2: Verify RED**

Run `uv run pytest tests/test_cli.py -q` and confirm scripts are absent.

- [ ] **Step 3: Implement CLI composition**

`scripts/train.py` prints resolved device, parameter count, initial/final loss, step, tokens, elapsed time, metrics path, and latest checkpoint as JSON. `scripts/generate.py` loads config/tokenizer/checkpoint and prints decoded text. `scripts/check_mps.py` explicitly selects MPS, performs a float32 tensor operation plus tiny GPT forward/backward, and prints device, torch version, loss, and gradient status as JSON.

- [ ] **Step 4: Verify GREEN and run actual MPS smoke**

```bash
uv run pytest tests/test_cli.py -q
uv run python scripts/check_mps.py --config configs/smoke.yaml
```

Expected: the second command reports `"device": "mps"` and finite loss/gradients; CPU fallback is not accepted.

- [ ] **Step 5: Commit**

```bash
git add scripts/train.py scripts/generate.py scripts/check_mps.py tests/test_cli.py
git commit -m "feat: add safe M1 training CLIs"
```

### Task 9: Execute the M1 save-exit-resume-generate workflow

**Files:**
- Generated and ignored: `outputs/m1-smoke/tokenizer/*`
- Generated and ignored: `outputs/m1-smoke/data/*`
- Generated and ignored: `outputs/m1-smoke/run/*`
- Update: `docs/m0-environment.md`
- Update: `README.md`

**Interfaces:**
- Consumes: all previous tasks.
- Produces: actual M1 evidence and reproducible commands.

- [ ] **Step 1: Train tokenizer and pretokenize the fixture**

```bash
uv run python scripts/train_tokenizer.py --input tests/fixtures/m1_smoke.txt --output outputs/m1-smoke/tokenizer --vocab-size 512
uv run python scripts/pretokenize.py --input tests/fixtures/m1_smoke.txt --tokenizer outputs/m1-smoke/tokenizer/tokenizer.json --output outputs/m1-smoke/data/train.bin --split train
```

Expected: tokenizer and manifest commands exit 0, special IDs match 0-3, and the shard uses `uint16`.

- [ ] **Step 2: Train the first bounded segment on explicit MPS**

```bash
time uv run python scripts/train.py --config configs/smoke.yaml --device mps --max-steps 20 --overfit-single-batch
```

Expected: finishes far below 30 minutes, reports step 20, a lower final loss, and `step-000020.pt`.

- [ ] **Step 3: Simulate exit and resume in a new process**

```bash
time uv run python scripts/train.py --config configs/smoke.yaml --device mps --resume outputs/m1-smoke/run/checkpoints/step-000020.pt --max-steps 40 --overfit-single-batch
```

Expected: begins from completed step 20 and ends at step 40 without resetting tokens, optimizer, or scheduler.

- [ ] **Step 4: Generate from the resumed checkpoint**

```bash
uv run python scripts/generate.py --config configs/smoke.yaml --device mps --checkpoint outputs/m1-smoke/run/checkpoints/step-000040.pt --prompt "Jay-LLM"
```

Expected: exits 0 and returns UTF-8-decodable text produced from the random-initialized-and-trained tiny model.

- [ ] **Step 5: Record measured evidence in docs and commit**

Write only measured versions, MPS result, artifact sizes, loss values, steps, tokens, and elapsed time. Do not present the smoke loss as evidence of formal model quality.

```bash
git add README.md docs/m0-environment.md
git commit -m "docs: record M0 M1 verification workflow"
```

### Task 10: Full verification and reference-integrity audit

**Files:**
- Modify only if verification finds a real issue: files from Tasks 1-9.

**Interfaces:**
- Consumes: complete project and fixed reference repository.
- Produces: final evidence bundle; no new feature behavior.

- [ ] **Step 1: Run the full automated suite and static checks**

```bash
uv run pytest -q
uv run ruff check .
uv run python -m compileall -q src scripts tests
```

Expected: all three commands exit 0 with zero failures/errors.

- [ ] **Step 2: Re-run the critical real-surface checks**

```bash
uv run python scripts/check_mps.py --config configs/smoke.yaml
uv run python scripts/generate.py --config configs/smoke.yaml --device mps --checkpoint outputs/m1-smoke/run/checkpoints/step-000040.pt --prompt "Jay-LLM"
```

Expected: explicit MPS, finite backward pass, and decoded generation.

- [ ] **Step 3: Measure project/data/download budget**

```bash
du -sh . .venv outputs data
du -sh "$HOME/Library/Caches/uv" 2>/dev/null || true
find outputs data -type f -size +1G -print
```

Expected: no file exceeds 1 GB, project artifacts remain far below 1 GB, and recorded training is below 30 minutes.

- [ ] **Step 4: Prove the reference repository was untouched**

```bash
git -C /Users/jay/.codex/visualizations/2026/07/22/019f88a4-e30a-7172-af87-7bd2248bd7e2/work/LLMs-from-scratch rev-parse HEAD
git -C /Users/jay/.codex/visualizations/2026/07/22/019f88a4-e30a-7172-af87-7bd2248bd7e2/work/LLMs-from-scratch status --short
```

Expected: exact HEAD `f77106d3c66dc249e6b16e4b056534b4ca1820e6` and empty status output.

- [ ] **Step 5: Audit repository state**

```bash
git status --short
git log --oneline --decorate -10
git diff --check HEAD
```

Expected: no unintended tracked artifacts, no whitespace errors, and M0/M1 commits visible.
