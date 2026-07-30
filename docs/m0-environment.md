# M0 Environment Record

Checked on 2026-07-30 in `/Volumes/Game/work/LLM大模型`.

## Observed before dependency setup

- Host: Apple M4 MacBook Air, 10 CPU cores, 16 GB unified memory, arm64.
- Operating system: macOS 26.5.2.
- Project volume free space: approximately 251 GiB.
- System Python: `/usr/bin/python3`, version 3.9.6; intentionally unused.
- Isolated Python available: CPython 3.12.11 under the existing uv Python store.
- PyTorch was not installed, so MPS could not yet be tested.
- Project root was empty and not inside another Git repository.

## uv bootstrap

The existing CPython 3.12 is marked `EXTERNALLY-MANAGED`, so `pip --user` correctly refused to modify it. The standalone official installer was used with path modification disabled:

```bash
curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
```

Installed executable: `/Users/jay/.local/bin/uv`, version 0.12.0. The main binary measured approximately 38 MB.

## Reference repository

- Location: `/Users/jay/.codex/visualizations/2026/07/22/019f88a4-e30a-7172-af87-7bd2248bd7e2/work/LLMs-from-scratch`
- Required and observed commit: `f77106d3c66dc249e6b16e4b056534b4ca1820e6`
- Initial status: clean.
- Initial size: approximately 10 MB.

The reference checkout is read-only for this project.

## Locked environment

- uv: 0.12.0 at `/Users/jay/.local/bin/uv`.
- Python: 3.12.11 in the project `.venv`.
- PyTorch: 2.13.0.
- tokenizers: 0.23.1.
- NumPy: 2.5.1.
- PyYAML: 6.0.3.
- pytest: 9.1.1.
- Ruff: 0.16.0.

Before `uv sync`, the existing uv cache measured 181,740 KiB. After sync it measured 817,604 KiB, a 635,864 KiB (approximately 621 MiB) increase. No corpus was downloaded. After executing M1, `.venv` measured 661,364 KiB and the complete project including `.venv` and generated smoke artifacts measured 666,604 KiB, below 1 GiB.

## Explicit MPS evidence

Command:

```bash
uv run python scripts/check_mps.py --config configs/smoke.yaml
```

Observed JSON fields:

- device: `mps`;
- `mps_built`: true;
- `mps_available`: true;
- PyTorch: 2.13.0;
- smoke parameter count: 167,296;
- float32 loss: 6.255949974060059;
- gradients finite: true;
- tensor probe: `[2.0, 4.0]`.

The formal `configs/jay-llm-50m.yaml` model was instantiated on CPU only for counting and contains exactly 50,045,952 trainable parameters. It was not trained.

## Tokenizer and shard evidence

- Temporary vocabulary: 512.
- Special IDs: pad=0, unk=1, bos=2, eos=3.
- Training fixture characters: 1,531.
- Tokenizer measurement: 1,573 tokens, zero unk, character coverage 1.0, compression ratio 0.9732994278448824.
- Tokenizer SHA-256: `2b2a7484d1a6f765aca5dd727912c100ba0c4e30756b82503c750d9d9cea41ce`.
- Pretokenized shard: 41 documents, 1,535 tokens, 3,070 bytes, little-endian `uint16`.
- Generated tokenizer/data artifacts: each individual file is measured in KiB.

## Save, exit, resume, and generation evidence

First MPS process, target step 20:

- initial loss: 6.263456344604492;
- final evaluated loss: 0.22754541039466858;
- cumulative tokens: 2,560;
- trainer elapsed time: 2.108153917000891 seconds;
- complete command wall time: 4.26 seconds.

Second MPS process, resumed from `step-000020.pt` to target step 40:

- resumed initial loss: 0.22754541039466858;
- final evaluated loss: 0.029503826051950455;
- cumulative tokens: 5,120;
- trainer elapsed time: 1.7730047909999485 seconds;
- complete command wall time: 4.31 seconds.

The JSONL log contains exactly 40 rows. Its transition is continuous: step 20 records 2,560 cumulative tokens and step 21 records 2,688; no counter resets on resume.

Checkpoint measurements:

- `step-000020.pt`: approximately 2.0 MiB, SHA-256 `2ef9a6b80828cfee6108d4389e518d4cdc23261876595535b1ff43e8d7738865`.
- `step-000040.pt`: approximately 2.0 MiB, SHA-256 `9a96f5e4968fd7762b1ec7a2d981866f418a9b28d9562bdf9e32bfa6fda3279c`.
- Complete ignored `outputs/` tree after M1: 4,068 KiB.

The first real MPS resume attempt exposed that `torch.load(map_location="mps")` also moved saved CPU RNG ByteTensors to MPS. No training update or metric row occurred before that failure. A real-MPS regression test was added, RNG state tensors are now converted back to CPU at the RNG API boundary, and the repeated resume command completed.

Generation from the step 40 checkpoint in a new MPS process produced 32 new tokens and decoded to:

```text
Jay-LLM 生命周期并形成可继续扩展的敂敂
```

This small-data memorization result proves only the M1 engineering loop. It is not a field result, model-quality claim, formal corpus approval, or completion of `Jay-LLM-50M` training.

## Final verification audit

Fresh commands after implementation reported:

- `uv run pytest -q`: 45 passed in 12.14 seconds.
- `uv run ruff check .`: all checks passed.
- `uv run python -m compileall -q src scripts tests`: exit 0.
- repeated explicit MPS forward/backward: device `mps`, finite loss and gradients.
- repeated step 40 generation: checkpoint step 40 and 32 decoded new tokens.
- project size including `.venv`: 651 MiB; `.venv`: 646 MiB; ignored `outputs/`: 4.0 MiB.
- no non-Git project file larger than 1 GiB.
- metrics continuity query: true for 40 rows, step 20→21, and 2,560→2,688 cumulative tokens.

The final reference audit returned commit `f77106d3c66dc249e6b16e4b056534b4ca1820e6`, empty `git status --short`, and a clean `git diff --quiet` result. The reference repository was not modified.
