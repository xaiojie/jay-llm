# Jay-LLM Data and License Policy

## M0/M1 permitted data

M1 may use only the tiny tracked fixture under `tests/fixtures/`. Its sentences are verbatim excerpts from the user-provided `JAY_LLM_NEW_PROJECT_HANDOFF.md`, whose SHA-256 is `2ec94060cc4dc19db4f6c3ddb589c52c69e22eb58d00287f86996025b7e955dc`.

The fixture is authorized only for local smoke tests. It must not be described as a licensed general-purpose corpus, redistributed as a dataset, or incorporated into a formal checkpoint.

## M2 approved offline sources

M2 uses seven manually downloaded local files audited in `configs/m2-sources.yaml` (acquisition date `2026-07-30`, aggregate size `263,986,609` bytes, strictly under the `300,000,000`-byte gate; the complete 3.3 GB Chinese Wikipedia dump is prohibited). Project code never downloads corpus files.

| Source ID | Kind | License | Catalog copyright | Bytes | SHA-256 | Download URL / Resolved URL |
|---|---|---|---|---:|---|---|
| `zhwiki-20260701-p1p187712` | `wikimedia_xml_bz2` | `CC BY-SA 4.0 OR GFDL` | `null` | `254,477,992` | `9eb2b04d0a075d024e6bbebd7d2ea1e9afff0f0d8400cdffd19ca58433098b1c` (SHA-1 `d875bd3c8a4a2ef7ad5a52ba2006279286ca42bd`, MD5 `8f084ff6e23f78e5b6b9044e2c7d5356`) | `https://dumps.wikimedia.org/zhwiki/20260701/zhwiki-20260701-pages-articles-multistream1.xml-p1p187712.bz2` (same resolved URL) |
| `gutenberg-23950` | `gutenberg_text` | `Project Gutenberg License; underlying work public domain in the USA` | `false` | `1,863,656` | `ed422e10c16c19af7ca7b09ca0320012e60776b3d7cb054769b8f7d9a19aea7d` | `https://www.gutenberg.org/ebooks/23950.txt.utf-8` -> `https://www.gutenberg.org/cache/epub/23950/pg23950.txt` |
| `gutenberg-23962` | `gutenberg_text` | `Project Gutenberg License; underlying work public domain in the USA` | `false` | `2,264,069` | `af3c9e408c0c58595b666ed9981b6fa1e9343f4bbc78309b1cb0818c32fc1f58` | `https://www.gutenberg.org/ebooks/23962.txt.utf-8` -> `https://www.gutenberg.org/cache/epub/23962/pg23962.txt` |
| `gutenberg-24032` | `gutenberg_text` | `Project Gutenberg License; underlying work public domain in the USA` | `false` | `853,632` | `98a08c88b154cfef2e6a4436f124b1e29254839c04cf0bc4538ce1fc87610393` | `https://www.gutenberg.org/ebooks/24032.txt.utf-8` -> `https://www.gutenberg.org/cache/epub/24032/pg24032.txt` |
| `gutenberg-24141` | `gutenberg_text` | `Project Gutenberg License; underlying work public domain in the USA` | `false` | `1,176,833` | `ce0871bd42b1ac58eb8216daa59708488bfb14b1582ad0b6284c27dedfe60e4f` | `https://www.gutenberg.org/ebooks/24141.txt.utf-8` -> `https://www.gutenberg.org/cache/epub/24141/pg24141.txt` |
| `gutenberg-24264` | `gutenberg_text` | `Project Gutenberg License; underlying work public domain in the USA` | `false` | `2,663,455` | `ff1526996bf4b81807651921a85e5c1c0f1d1d123c9fa4553057ba6a3ec72011` | `https://www.gutenberg.org/ebooks/24264.txt.utf-8` -> `https://www.gutenberg.org/cache/epub/24264/pg24264.txt` |
| `gutenberg-25559` | `gutenberg_text` | `Project Gutenberg License; underlying work public domain in the USA` | `false` | `686,972` | `6d11c37512817cbea6fe1965392eb5e3ed133164b8a37601e5835bb6bed05ad3` | `https://www.gutenberg.org/ebooks/25559.txt.utf-8` -> `https://www.gutenberg.org/cache/epub/25559/pg25559.txt` |

### Attribution, cleaning, and storage rules

- **Wikimedia attribution**: retained per processed JSONL record through `title`, `revision_or_ebook_id` (revision ID), stable `oldid` `source_url`, and `CC BY-SA 4.0 OR GFDL` `license` metadata.
- **Gutenberg boundaries**: Project Gutenberg header and footer license/trademark blocks are stripped before tokenization so they are excluded from model input, while the immutable raw files and source verification records remain local.
- **Transformations**: streaming BZip2/XML extraction (namespace 0, non-redirect) and Gutenberg chapter chunking (<=8,000 chars), MediaWiki markup removal (`mwparserfromhell`), Unicode `NFKC`, Traditional-to-Simplified conversion (OpenCC `t2s`), control/whitespace cleanup, minimum 200-character filtering, exact SHA-256 text deduplication, 4:1 / 12,000,000-character Wikipedia cap, and deterministic 90%/5%/5% document-ID hash splitting.
- **Local ignored artifacts**: raw corpora (`data/raw/m2/`), processed split JSONL (`outputs/m2-pilot/corpus/`), token shards (`outputs/m2-pilot/data/`), metrics, and checkpoints are local ignored artifacts and must never be committed to Git.

## Requirements for future data

Before any future milestone imports a new source, its manifest must record:

- source name and stable location;
- copyright holder or public-domain basis;
- exact license and redistribution terms;
- acquisition date and file SHA-256;
- document, character, and token counts;
- train/validation/test split counts;
- cleaning and normalization operations.

Sources with missing, incompatible, or ambiguous training rights are rejected. Credentials, private chats, customer data, and confidential project material are rejected unless the user supplies explicit scope and authorization.

## Resource gate

No corpus download may occur automatically in project code. M2 enforces a `300,000,000`-byte total raw-source gate, and any future individual or aggregate download expected to exceed 1 GB requires a new explicit user decision. Before any long run, report expected disk use, memory use, tokens, and wall-clock time.
