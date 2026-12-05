import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "script",
    ["train.py", "generate.py", "check_mps.py", "verify_sources.py", "prepare_corpus.py"],
)
def test_cli_help_exits_zero(script: str) -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script), "--help"],
        text=True,
        capture_output=True,
        cwd=PROJECT_ROOT,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_train_cli_rejects_target_above_frozen_config_before_loading_artifacts() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/train.py"),
            "--config",
            str(PROJECT_ROOT / "configs/smoke.yaml"),
            "--device",
            "cpu",
            "--max-steps",
            "41",
        ],
        text=True,
        capture_output=True,
        cwd=PROJECT_ROOT,
        check=False,
    )

    assert result.returncode != 0
    assert "max_steps" in result.stderr
