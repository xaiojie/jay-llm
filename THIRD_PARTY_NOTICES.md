# Third-Party Notices

## reasoning-from-scratch Appendix G

The Chainlit interaction pattern in `scripts/chat_app.py` is adapted from:

- Project: `rasbt/reasoning-from-scratch`
- Source: `chG/01_main-chapter-code/qwen3_chat_interface_multiturn.py`
- Commit: `d7c1f90b28b206e2f67ab9da0259c7b958bd7715`
- Copyright: 2025-2026 Sebastian Raschka
- License: Apache License 2.0; see `LICENSES/Apache-2.0.txt`

Jay-LLM modifications replace the Qwen3 model, tokenizer, ChatML prompt, KV-cache generator, checkpoint loader, and long-context defaults with the native Jay-LLM inference runtime, bounded stateless continuation, and Unicode-safe ByteLevel decoding.

## mwparserfromhell

Used as a runtime dependency to parse and strip MediaWiki markup from offline Wikipedia XML dumps without copying upstream source into this repository:

- Package: `mwparserfromhell`
- Upstream URL: https://github.com/earwig/mwparserfromhell
- License: MIT License

## opencc-python-reimplemented / OpenCC

Used as a runtime dependency for Traditional-to-Simplified (`t2s`) Chinese conversion without copying upstream source into this repository:

- Package: `opencc-python-reimplemented`
- Upstream URLs: https://github.com/yichen0831/opencc-python and https://github.com/BYVoid/OpenCC
- License: Apache License 2.0; see `LICENSES/Apache-2.0.txt`
