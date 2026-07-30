# Jay-LLM Data and License Policy

## M0/M1 permitted data

M1 may use only the tiny tracked fixture under `tests/fixtures/`. Its sentences are verbatim excerpts from the user-provided `JAY_LLM_NEW_PROJECT_HANDOFF.md`, whose SHA-256 is `2ec94060cc4dc19db4f6c3ddb589c52c69e22eb58d00287f86996025b7e955dc`.

The fixture is authorized only for local smoke tests. It must not be described as a licensed general-purpose corpus, redistributed as a dataset, or incorporated into a formal checkpoint.

## Requirements for future data

Before M2 imports any new source, its manifest must record:

- source name and stable location;
- copyright holder or public-domain basis;
- exact license and redistribution terms;
- acquisition date and file SHA-256;
- document, character, and token counts;
- train/validation/test split counts;
- cleaning and normalization operations.

Sources with missing, incompatible, or ambiguous training rights are rejected. Credentials, private chats, customer data, and confidential project material are rejected unless the user supplies explicit scope and authorization.

## Resource gate

No corpus download may occur in M0/M1. Any future individual or aggregate download expected to exceed 1 GB requires a new explicit user decision. Before any long run, report expected disk use, memory use, tokens, and wall-clock time.
