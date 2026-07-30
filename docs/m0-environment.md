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

## Pending evidence

Dependency versions, explicit MPS compute/backward evidence, environment size, training time, and M1 loss/checkpoint measurements are recorded only after their commands run.
