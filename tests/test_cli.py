import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "script",
    [
        "train.py",
        "generate.py",
        "check_mps.py",
        "verify_sources.py",
        "prepare_corpus.py",
        "train_tokenizer.py",
        "pretokenize.py",
    ],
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


def test_train_tokenizer_cli_rejects_non_train_jsonl_split(tmp_path: Path) -> None:
    dummy = tmp_path / "validation.jsonl"
    dummy.write_text("{}\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/train_tokenizer.py"),
            "--input",
            str(dummy),
            "--input-format",
            "jsonl",
            "--expected-split",
            "validation",
            "--output",
            str(tmp_path / "out"),
            "--vocab-size",
            "300",
        ],
        text=True,
        capture_output=True,
        cwd=PROJECT_ROOT,
        check=False,
    )

    assert result.returncode != 0
    assert "expected-split train" in result.stderr


def test_pretokenize_cli_rejects_mismatched_expected_split(tmp_path: Path) -> None:
    dummy = tmp_path / "validation.jsonl"
    dummy.write_text("{}\n", encoding="utf-8")
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/pretokenize.py"),
            "--input",
            str(dummy),
            "--input-format",
            "jsonl",
            "--expected-split",
            "validation",
            "--split",
            "train",
            "--tokenizer",
            str(tok),
            "--output",
            str(tmp_path / "train.bin"),
        ],
        text=True,
        capture_output=True,
        cwd=PROJECT_ROOT,
        check=False,
    )

    assert result.returncode != 0
    assert "--expected-split must equal --split" in result.stderr


def test_check_mps_rejects_probe_above_ten_before_device_selection() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/check_mps.py"),
            "--config",
            str(PROJECT_ROOT / "configs/smoke.yaml"),
            "--optimizer-steps",
            "11",
        ],
        text=True,
        capture_output=True,
        cwd=PROJECT_ROOT,
        check=False,
    )

    assert result.returncode != 0
    assert "in [1, 10]" in result.stderr
