# Third-Party Notices

## reasoning-from-scratch Appendix G

The Chainlit interaction pattern in `scripts/chat_app.py` is adapted from:

- Project: `rasbt/reasoning-from-scratch`
- Source: `chG/01_main-chapter-code/qwen3_chat_interface_multiturn.py`
- Commit: `d7c1f90b28b206e2f67ab9da0259c7b958bd7715`
- Copyright: 2025-2026 Sebastian Raschka
- License: Apache License 2.0; see `LICENSES/Apache-2.0.txt`

Jay-LLM modifications replace the Qwen3 model, tokenizer, ChatML prompt, KV-cache generator, checkpoint loader, and long-context defaults with the native Jay-LLM inference runtime, bounded stateless continuation, and Unicode-safe ByteLevel decoding.
