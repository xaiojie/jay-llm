#!/usr/bin/env python3
"""Serve the stateless Jay-LLM M1.5 completion interface with Chainlit."""

# Copyright (c) 2025-2026 Sebastian Raschka under Apache License 2.0.
# Chainlit interaction pattern adapted from reasoning-from-scratch Appendix G,
# commit d7c1f90b28b206e2f67ab9da0259c7b958bd7715.
# Modified for Jay-LLM: native checkpoint loading, bounded continuation,
# stateless prompts, and Unicode-safe ByteLevel output.

from __future__ import annotations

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


@chainlit.on_chat_start
async def on_chat_start() -> None:
    """Show the loaded checkpoint and its capability boundary."""

    await chainlit.Message(content=build_intro(RUNTIME, SETTINGS), author="Jay-LLM").send()


@chainlit.on_message
async def on_message(message: chainlit.Message) -> None:
    """Generate one independent continuation and stream Unicode-safe chunks."""

    try:
        prepared = RUNTIME.prepare_prompt(message.content)
    except Exception as error:
        await chainlit.Message(content=f"本地推理失败：{error}", author="Jay-LLM").send()
        return

    if prepared.truncated:
        await chainlit.Message(
            content=(
                f"输入编码为 {prepared.original_token_count} token，超过上下文长度 "
                f"{RUNTIME.config.model.context_length}；已保留最后 "
                f"{RUNTIME.config.model.context_length} token。"
            ),
            author="Jay-LLM",
        ).send()

    out_message = chainlit.Message(content="", author="Jay-LLM")
    await out_message.send()
    visible_output = False
    try:
        decoder = BufferedTokenDecoder(RUNTIME.tokenizer)
        async with INFERENCE_LOCK:
            token_stream = stream_generate(
                RUNTIME.model,
                prepared.input_ids,
                max_new_tokens=SETTINGS.max_new_tokens,
                context_length=RUNTIME.config.model.context_length,
                temperature=SETTINGS.temperature,
                top_k=SETTINGS.top_k,
                eos_id=SPECIAL_TOKEN_IDS["<|eos|>"],
            )
            try:
                for token in token_stream:
                    token_id = int(token.squeeze().item())
                    if token_id == SPECIAL_TOKEN_IDS["<|eos|>"]:
                        break
                    piece = decoder.push(token_id)
                    if piece:
                        await out_message.stream_token(piece)
                        visible_output = True
            finally:
                token_stream.close()

        final_piece = decoder.flush()
        if final_piece:
            await out_message.stream_token(final_piece)
            visible_output = True
        if not visible_output:
            await out_message.stream_token("模型未产生可见续写（可能立即生成了 EOS）。")
    except Exception as error:
        await out_message.stream_token(f"本地推理失败：{error}")
    await out_message.update()
