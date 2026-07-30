"""Pure support code for the stateless Jay-LLM completion interface."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer

from jay_llm.inference import InferenceRuntime


def _resolve_env_path(value: str, *, project_root: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _parse_positive_int(value: str, *, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _parse_non_negative_float(value: str, *, name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a finite non-negative number") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return parsed


@dataclass(frozen=True, slots=True)
class CompletionSettings:
    """Validated environment configuration for the local Chainlit app."""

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
        """Build settings from Chainlit-compatible environment variables."""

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


@dataclass(slots=True)
class BufferedTokenDecoder:
    """Buffer ByteLevel token IDs until they form Unicode-safe text."""

    tokenizer: Tokenizer
    _pending_ids: list[int] = field(default_factory=list)

    def push(self, token_id: int) -> str:
        """Append one ID and return a stable decoded chunk when available."""

        self._pending_ids.append(token_id)
        decoded = self.tokenizer.decode(self._pending_ids, skip_special_tokens=True)
        if "\ufffd" in decoded:
            return ""
        self._pending_ids.clear()
        return decoded

    def flush(self) -> str:
        """Return the final safe chunk and discard an incomplete byte sequence."""

        if not self._pending_ids:
            return ""
        decoded = self.tokenizer.decode(self._pending_ids, skip_special_tokens=True)
        self._pending_ids.clear()
        return "" if "\ufffd" in decoded else decoded


def build_intro(runtime: InferenceRuntime, settings: CompletionSettings) -> str:
    """Describe the loaded runtime and its explicit capability boundary."""

    return (
        "## Jay-LLM M1.5 本地续写演示\n\n"
        f"- 设备：`{runtime.device.type}`\n"
        f"- checkpoint：step `{runtime.state.step}`\n"
        f"- 上下文长度：`{runtime.config.model.context_length}` token\n"
        f"- 本次最多生成：`{settings.max_new_tokens}` token\n\n"
        "每条输入独立处理，界面中可见的历史消息不会送回模型。"
        "当前模型只做文本续写，不是聊天模型，也没有指令遵循能力。"
    )
