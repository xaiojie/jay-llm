# Jay-LLM M2 Data & 7M Pilot Report

Measured evidence for the Jay-LLM M2 offline Chinese corpus pipeline, 24K train-only ByteLevel BPE tokenizer, and bounded Apple Silicon MPS 7M pretraining pilot.

## Sources and licenses

Offline verification (`scripts/verify_sources.py --catalog configs/m2-sources.yaml --output outputs/m2-pilot/manifests/source-verification.json`) confirmed all 7 manually downloaded files with zero network requests and zero source mutations:

- Acquisition date: `2026-07-30`
- Source count: `7`
- Total raw bytes: `263,986,609` bytes (`252M` on disk under `data/raw/m2/`, below the `300,000,000`-byte hard budget)

| Source ID | Title / Scope | License | Catalog Copyright | Bytes | SHA-256 |
|---|---|---|---|---:|---|
| `zhwiki-20260701-p1p187712` | Chinese Wikipedia multistream1 (`p1p187712`) | `CC BY-SA 4.0 OR GFDL` | `null` | `254,477,992` | `9eb2b04d0a075d024e6bbebd7d2ea1e9afff0f0d8400cdffd19ca58433098b1c` |
| `gutenberg-23950` | 三國志演義 | Project Gutenberg License; underlying work public domain in the USA | `false` | `1,863,656` | `ed422e10c16c19af7ca7b09ca0320012e60776b3d7cb054769b8f7d9a19aea7d` |
| `gutenberg-23962` | 西遊記 | Project Gutenberg License; underlying work public domain in the USA | `false` | `2,264,069` | `af3c9e408c0c58595b666ed9981b6fa1e9343f4bbc78309b1cb0818c32fc1f58` |
| `gutenberg-24032` | 儒林外史 | Project Gutenberg License; underlying work public domain in the USA | `false` | `853,632` | `98a08c88b154cfef2e6a4436f124b1e29254839c04cf0bc4538ce1fc87610393` |
| `gutenberg-24141` | 警世通言 | Project Gutenberg License; underlying work public domain in the USA | `false` | `1,176,833` | `ce0871bd42b1ac58eb8216daa59708488bfb14b1582ad0b6284c27dedfe60e4f` |
| `gutenberg-24264` | 紅樓夢 | Project Gutenberg License; underlying work public domain in the USA | `false` | `2,663,455` | `ff1526996bf4b81807651921a85e5c1c0f1d1d123c9fa4553057ba6a3ec72011` |
| `gutenberg-25559` | 中國小說史略 | Project Gutenberg License; underlying work public domain in the USA | `false` | `686,972` | `6d11c37512817cbea6fe1965392eb5e3ed133164b8a37601e5835bb6bed05ad3` |

Wikipedia checksums additionally matched official Wikimedia digests:

- SHA-1: `d875bd3c8a4a2ef7ad5a52ba2006279286ca42bd`
- MD5: `8f084ff6e23f78e5b6b9044e2c7d5356`

## Cleaning and splits

`scripts/prepare_corpus.py --catalog configs/m2-sources.yaml --output outputs/m2-pilot/corpus --wikipedia-character-cap 12000000` completed in `real 107.57s` (`user 104.22s`, `sys 2.18s`), streaming Wikipedia XML without decompressing the full XML to disk.

### Source acceptance summary

- Total accepted documents: `2,358`
- Total accepted normalized characters: `15,123,336`
- Wikipedia accepted characters: `11,998,323` (`79.34%`, strictly `<= 12,000,000`)
- Gutenberg accepted characters: `3,125,013` (`20.66%`, within the 15%–25% gate)

| Source ID | Accepted Docs | Accepted Chars | Share of Chars |
|---|---:|---:|---:|
| `zhwiki-20260701-p1p187712` | `1,804` | `11,998,323` | `79.34%` |
| `gutenberg-24264` (红楼梦) | `158` | `898,444` | `5.94%` |
| `gutenberg-23962` (西游记) | `125` | `742,884` | `4.91%` |
| `gutenberg-23950` (三国志演义) | `116` | `614,684` | `4.06%` |
| `gutenberg-24141` (警世通言) | `65` | `378,550` | `2.50%` |
| `gutenberg-24032` (儒林外史) | `46` | `271,294` | `1.79%` |
| `gutenberg-25559` (中国小说史略) | `44` | `219,157` | `1.45%` |

### Rejection counts

- `empty_or_short` (< 200 normalized characters): `146`
- `exact_duplicate`: `2`
- `extraction_empty`: `0`
- `wikipedia_character_cap` (streaming stop trigger): `1`

### Deterministic 90/5/5 split and token shards

| Split | Docs | Normalized Chars | JSONL Bytes | JSONL SHA-256 | Shard Tokens (`uint16`) | Shard Bytes |
|---|---:|---:|---:|---|---:|---:|
| `train` | `2,130` | `13,906,640` | `37,576,859` | `f9daeb2be9afc89d97dfec5d467e8f0d48fb92d21cfe53a4cbf8e771d43e58ac` | `8,966,916` | `17,933,832` |
| `validation` | `107` | `593,724` | `1,618,020` | `f5ad25486a2a7e9e537208c360647ffde7497d4ce764a13587c5c09bfbe46a6c` | `395,173` | `790,346` |
| `test` | `121` | `622,972` | `1,664,988` | `a55be7efb3de985854403b5b7cd88eb46d4083a2f20dd1d33fde010b43a32ad6` | `403,319` | `806,638` |

Every shard uses `dtype=uint16`, `endianness=little`, `eos_id=3`, exact `byte_count == token_count * 2`, and `tokenizer_sha256 == 920de288ec54c5af40f8825688582ccfeb46595e658d0bff10e5197db59fd5f4`.

## Tokenizer

Trained exclusively from `outputs/m2-pilot/corpus/train.jsonl` (`--input-format jsonl --expected-split train`) in `real 20.33s` (`user 48.64s`, `sys 15.35s`):

- Type & version: `bytelevel_bpe`, `tokenizers==0.23.1`
- Vocabulary size: `24,000` (requested `24,000`)
- Special token IDs: `<|pad|>=0`, `<|unk|>=1`, `<|bos|>=2`, `<|eos|>=3`
- Source file: `["train.jsonl"]` (`source_sha256`: `7b0d3d0c8881552df4b9daf9fa728737f05956bfb73b42979669acaabcb9a135`)
- Tokenizer SHA-256: `920de288ec54c5af40f8825688582ccfeb46595e658d0bff10e5197db59fd5f4`
- Train corpus characters: `13,906,640`
- Train corpus tokens (pre-EOS): `8,964,786` (`+ 2,130` EOS = `8,966,916` in `train.bin`)
- Unknown tokens (`unk_count`): `0` (`character_coverage = 1.0`)
- Compression ratio: `1.55125` characters/token
- Mixed Chinese/English/punctuation round-trip verified exact across 3 test strings (`人工智能的发展正在改变现代社会。`, `Jay-LLM 24K ByteLevel BPE tokenizer round-trip test!`, `《红楼梦》与中文维基百科混合语料：2026-07-30。`).

## Model and resource probe

Frozen configuration `configs/m2-pilot-7m.yaml` initialized randomly with `seed=123` (no M1 weights loaded):

- Architecture: `vocab_size=24000`, `context_length=128`, `embedding_dim=128`, `num_layers=4`, `num_heads=4`, `ffn_hidden_dim=512`, `dropout=0.1`, `qkv_bias=false`, `tie_input_output_embeddings=false`
- Exact trainable parameters: `6,952,192`
- Host & runtime: Apple M4 (`16 GiB` unified memory), PyTorch `2.13.0`, explicit `mps`, `float32`
- Two-step full-shape MPS probe (`scripts/check_mps.py --config configs/m2-pilot-7m.yaml --full-shape --optimizer-steps 2`):
  - Shape: `batch_size=8`, `context_length=128`, `gradient_accumulation_steps=4`, `optimizer_steps=2` (`8,192` tokens)
  - Elapsed: `1.2964s` (`6,318.97 tokens/s`)
  - Loss: `10.1066`, `gradients_finite=true`
  - Calculated bounded target: `256` optimizer steps (`1,048,576` tokens)

## Training and resume

Executed in two separate OS processes on explicit `mps` (`float32`), both configured with `max_runtime_minutes=20.0`:

1. **Segment 1 (steps 0 -> 64)**:
   - Command: `/usr/bin/time -p uv run python scripts/train.py --config configs/m2-pilot-7m.yaml --device mps --max-steps 64`
   - Wall-clock: `real 14.29s` (`user 3.66s`, `sys 0.77s`), trainer elapsed `12.82s`
   - Outcome: `step=64`, `tokens_seen=262,144`, `initial_loss=10.12336`, `final_loss=7.35839`, `stopped_early=false`
   - Saved checkpoint: `outputs/m2-pilot/run/checkpoints/step-000064.pt` (`83,504,115` bytes)
2. **Segment 2 (steps 65 -> 256, resumed from `step-000064.pt`)**:
   - Command: `/usr/bin/time -p uv run python scripts/train.py --config configs/m2-pilot-7m.yaml --device mps --resume outputs/m2-pilot/run/checkpoints/step-000064.pt --max-steps 256`
   - Wall-clock: `real 42.44s` (`user 8.50s`, `sys 2.37s`), trainer elapsed `40.84s`
   - Resume continuity verified: `initial_loss=7.35838508605957` matched Segment 1 `final_loss` bit-for-bit; `metrics.jsonl` appended cleanly at `step=65` with `tokens_seen=266,240` (`+4,096`) and cosine LR continuing from `0.00044284` to `0.00044094`.
   - Outcome: `step=256`, `tokens_seen=1,048,576`, `stopped_early=false`
   - Final checkpoint: `outputs/m2-pilot/run/checkpoints/step-000256.pt` (`83,503,987` bytes)
3. **Total pilot compute**: `56.73s` combined wall-clock across both processes (far below the 20-minute ceiling). Total ignored disk footprint under `outputs/m2-pilot/`: `405M` (no file exceeds 1 GiB).

## Validation/test loss

Validation loss is averaged over `validation_batches=16` deterministic windows from `validation.bin`. `test.bin` was never opened during training and was evaluated **exactly once** after training completed.

| Step | Tokens Seen | Learning Rate | Train Loss (step) | Validation Loss (16 batches) | Validation Perplexity | Test Loss (16 batches) |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `4,096` | `0.0001000` | `10.1117` | — | — | — |
| `64` | `262,144` | `0.0004428` | `7.2431` | `7.3772` | `1,599.12` | — |
| `65` (resumed) | `266,240` | `0.0004409` | `7.3779` | — | — | — |
| `128` | `524,288` | `0.0002835` | `7.6597` | `7.1050` | `1,218.08` | — |
| `192` | `786,432` | `0.0001189` | `7.0650` | `7.0867` | `1,195.99` | — |
| `256` | `1,048,576` | `0.0000500` | `8.0707` | `7.2689` | `1,434.95` | `7.3372` (`ppl 1,536.41`) |

## Generation comparison

Greedy decoding (`--device mps --max-new-tokens 32`, `temperature=0.0`) on the five fixed prompts in `configs/m2-prompts.json` comparing deterministic random init (`outputs/m2-pilot/baseline/step-000000.pt`, `27,840,626` bytes) against the trained pilot (`outputs/m2-pilot/run/checkpoints/step-000256.pt`):

| Prompt | Step 0 (`step-000000.pt`) | Step 256 (`step-000256.pt`) |
|---|---|---|
| `人工智能的发展` | `人工智能的发展都督府道德经总是深处正好夫人的马哈迪塔吉克斯坦或称公元前放大е报雠马哈迪男女遐金融掺携带大中全国政协礼拜寺新华1836收入瘤罗马主教提取北部和蓉铜像民主党` | `人工智能的发展,\n\n\n,\n,\n,\n\n\n,,\n\n,,,,\n\n\n,,,\n\n\n,,,` |
| `中国历史上` | `中国历史上[U+FFFD]烟火 Ac腺极高重围指定二十二劾腮开展app第一届巴巴[U+FFFD]中国大陆的腮坐下标准化一周华南必须龙头7000进行排斥功绩在高香菱智利立方米以礼` | `中国历史上,\n\n,\n,,\n\n,,,\n\n\n,,,,,\n\n\n\n,,,,,\n\n\n` |
| `科学研究表明` | `科学研究表明[U+FFFD]熙之后在艾略袁尚翻身水晶扑在二战在二战量子态保证[U+FFFD]温州水晶内斯量子力学廖将来课题翻身高铁孝在二战htt沐的决定水晶德国用了的人口出生` | `科学研究表明,\n\n,\n,,\n\n,,\n\n,,,,\n\n\n\n\n,,,,,,,\n\n\n` |
| `在日常生活中` | `在日常生活中全权吃了饭1836斯拉夫珍珠、巫师1836灸无产阶级专政年代宣布的歌曲制度的出生做到距离般左翼维多调用弗朗西斯神舟五号株树木蒋回复北部和蓉封面附近的牒` | `在日常生活中,\n\n,\n,\n,\n\n\n,,\n\n,,,,\n\n\n,,,\n\n\n\n\n,,` |
| `Jay-LLM 是` | `Jay-LLM 是什叶派水晶扑腮消耗开展[U+FFFD]臭氧大洋商店[U+FFFD]叶剑英函数月份仍以坠毁熵龙头血球和的与其他蒋号的尽快〇科学和赵紫阳模仿传至参战住宅国公` | `Jay-LLM 是,\n\n\n,\n,\n,\n\n,\n,\n,\n,\n,\n,\n,\n\n,\n,,\n,` |

Observed differences:

- **UTF-8 validity**: Step 0 emitted `6` Unicode replacement characters (`U+FFFD`, shown as `[U+FFFD]` above) across the 5 prompts due to random partial byte-level token sequences; Step 256 emitted `0` replacement characters.
- **Degeneration & diversity**: Step 256 collapsed under greedy decoding into repetitive punctuation and newline tokens (`,` and `\n`) across all five prompts, reflecting extreme undertraining (`1,048,576` tokens over a `24,000`-token vocabulary) rather than coherent text generation.

## UI check

Verified the local Chainlit completion interface (`scripts/chat_app.py`) on `http://127.0.0.1:8000` with `JAY_LLM_CONFIG=configs/m2-pilot-7m.yaml`, `JAY_LLM_CHECKPOINT=outputs/m2-pilot/run/checkpoints/step-000256.pt`, `JAY_LLM_DEVICE=mps`, `JAY_LLM_MAX_NEW_TOKENS=32`:

- Confirmed header metadata rendered `设备: mps`, `checkpoint: step 256`, `上下文长度: 128 token`, `本次最多生成: 32 token`.
- Submitted `人工智能的发展` and confirmed streamed, nonempty, valid Unicode completion matching the CLI output with no UI error banner.
- Captured browser screenshot locally under ignored `output/playwright/m2-pilot-ui.png`, then stopped the M2 Chainlit process and verified port 8000 returned to idle. The default smoke UI configuration remains untouched.

## Limitations

- **Pilot-only compute budget**: This run exposed only `1,048,576` tokens (`256` optimizer steps, ~`11.7%` of a single epoch of `train.bin`), far below what is needed for coherent Chinese generation on a 24K vocabulary.
- **Unshuffled sequential shard ordering**: Because `prepare_corpus.py` processes all Gutenberg literature chunks before Wikipedia articles and `train.py` reads `train.bin` sequentially without document-level shuffling, steps 1–256 consumed only classical Chinese literature tokens and had not yet reached Wikipedia prose. This domain shift also explains the slight validation-loss uptick from step 192 (`7.0867`) to step 256 (`7.2689`) and the comma/newline greedy collapse.
- **No chat or instruction capability**: The model is an undertrained 7M-parameter base next-token predictor (`context_length=128`), not a chat assistant, QA system, or completed `Jay-LLM-50M` model.

## Reference-repository audit

Audited `/Users/jay/.codex/visualizations/2026/07/22/019f88a4-e30a-7172-af87-7bd2248bd7e2/work/LLMs-from-scratch`:

- `git rev-parse HEAD`: `f77106d3c66dc249e6b16e4b056534b4ca1820e6` (matches frozen commit)
- `git status --short`: empty
- `git diff --quiet`: exit code `0` (clean, unmodified)
