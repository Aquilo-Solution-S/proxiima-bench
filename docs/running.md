# Running the benchmark

For a review of the published results, run `uv run --frozen python reproduce.py` at the root. This guide covers fresh runs. They use external services, can incur charges and can send dataset text to the configured providers.

## Test locally

The test suite uses synthetic conversations and an in-memory implementation of the Proxiima interface. The lexical scorers need the NLTK tokenizer.

```sh
./scripts/fetch-datasets.sh tokenizer
uv run --frozen --group test pytest -q
```

Tests that compare labels to upstream corpora skip when those files are absent. To include those checks, fetch the relevant datasets first. See the [sources and terms](data.md#sources).

```sh
./scripts/fetch-datasets.sh longmemeval
./scripts/fetch-datasets.sh locomo
./scripts/fetch-datasets.sh bemula
./scripts/fetch-datasets.sh xquad
```

These commands write to the ignored `data/` directory. The LoCoMo download also installs the tokenizer. The script checks the file digests for LongMemEval-S, LoCoMo, XQuAD and the tokenizer. BEMULA uses a pinned Git checkout.

## Inspect a run

```sh
uv run --frozen --group harness python harness/run.py --help
uv run --frozen --group harness python harness/run.py locomo/fullctx-captions-haiku --limit 4
```

Without `--execute` the runner prints the selected configuration and any prerequisite store. It reads the same [receipts](../results/locomo/fullctx-captions-haiku/receipt.json) as the reproduction code. The recipe names correspond to the result directories.

## Run a full-context pilot

The two LoCoMo full-context controls need no memory service. They require the dataset, an Anthropic reader and secondary judge, and an authenticated Codex CLI for the primary judge. Set `ANTHROPIC_API_KEY` in your environment and verify access to the named models. The judge runs in a read-only Codex session. Model availability, CLI behavior and provider sampling can change.

```sh
uv run --frozen --group harness python harness/run.py locomo/fullctx-captions-haiku --limit 4 --execute
```

This sends four questions from the first conversation to the reader and judges. Check `runs/pilot-4/locomo/fullctx-captions-haiku/` for the report. Omitting `--limit` selects the full evaluation. Pilot runs are separate from full runs. Repeating an identical command resumes its checkpoints.

## Set up a local Proxiima host

Memory runs need a disposable benchmark store. The [local Rust host](../host/src/main.rs) binds only to loopback and trusts synthetic benchmark identities. Keep it isolated from real users and production data. Startup runs schema migrations. BEMULA exercises forgetting on the test data.

With Git and rustup installed, run the following at the repository root.

```sh
git clone --no-checkout https://github.com/Aquilo-Solution-S/Proxiima.git engine
git -C engine checkout --detach 41d1adb809477b4d3ac74cb936473a0ba325861a
cargo build --locked --release --manifest-path host/Cargo.toml
host/target/release/proxima-bench-host --build-receipt
```

The dependency checkout stays under the ignored `engine/` directory. The Rust toolchain file and Cargo lockfile pin the build. Follow the [engine setup at the evaluated revision](https://github.com/Aquilo-Solution-S/Proxiima/tree/41d1adb809477b4d3ac74cb936473a0ba325861a) for its database prerequisites. Supply credentials through the process environment.

| Setting | Purpose |
| --- | --- |
| `DATABASE_URL` | Dedicated PostgreSQL database with pgvector for the benchmark host. |
| `PROXIIMA_PLATFORM_DATABASE_URL` | Optional separate platform connection for the host. |
| `PROXIIMA_QUEUE_DATABASE_URL` | Connection for the harness to check completion of embedding jobs with `psql`. Defaults to `DATABASE_URL`. The role needs visibility across test owners. |
| `PROXIIMA_QDRANT_URL` | Qdrant endpoint. The paper used 1.20.2. Omitting it selects pgvector and changes the experiment. |
| `PROXIIMA_EMBED_BASE_URL`, `PROXIIMA_EMBED_API_KEY` | OpenAI-compatible embedding service and its credential. The original managed provider routing and caches are outside this repository. |
| `PROXIIMA_EMBED_MODEL`, `PROXIIMA_EMBED_DIM` | For QA set `amazon.titan-embed-text-v2:0` and `1024`. BEMULA used `mistral-embed` at 1,024 dimensions. |
| `BENCH_BIND` | Host address, default `127.0.0.1:31415`. Set `BENCH_PORT` in the Python process if changing the port. |

Start `host/target/release/proxima-bench-host` and leave it running during evaluation. Check the selected vector index and embedding configuration before ingesting. The Python runner refuses a hybrid search degraded to lexical only. A receipt describes the intended settings. The operator supplies the actual embedding service.

## Evaluate a memory policy

```sh
uv run --frozen --group harness python harness/run.py longmemeval/raw-haiku --limit 10 --execute
uv run --frozen --group harness python harness/run.py longmemeval/raw-k26-haiku --limit 10 --execute
```

The first command ingests ten cases and answers with 20 retrieved rounds. The second uses that store and expands the retrieval budget to 26. The source run and every dependent run must use the same sample and the same running store. New runs write under `runs/`. Keep their contents private, as they can include answers and source text.

| First run | Other runs on the same store |
| --- | --- |
| `longmemeval/raw-haiku` | `raw-k26-haiku`, `raw-sonnet`, `raw-k26-sonnet` |
| `longmemeval/fap-haiku` | `fap-sonnet` |
| `locomo/raw-haiku` | `raw-k26-haiku`, `raw-k50-haiku`, `raw-sonnet`, `raw-k26-sonnet` |
| `locomo/fap-haiku` | `fap-sonnet` |

Use a separate test store for each row, and another for `bemula`. The `fap-haiku` runs also pay for offline consolidation. The Sonnet recipes use Anthropic Message Batches. BEMULA uses the Haiku and Sonnet judges. Its current upstream snapshot can be used to exercise the protocol. The published BEMULA counts come from the earlier archival run.

For a new memory backend, implement [MemoryAdapter](../harness/proxima_bench/adapters/base.py) and pass it with [SuiteRunOptions](../harness/proxima_bench/suites/common.py) to [run_suite](../harness/proxima_bench/suites/__init__.py). The [synthetic LoCoMo evaluation](../harness/tests/test_locomo.py) demonstrates this path without model calls.
