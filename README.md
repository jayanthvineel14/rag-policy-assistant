# Policy Assistant (RAG)

Question answering over insurance policy documents. Every answer is grounded in the indexed documents, cites its sources, respects the caller's access level, and says so when the documents don't cover the question.

I built this to show how I put retrieval-augmented generation into production the same way I'd ship any other backend service: clear contracts, access control, guardrails, tests, and an evaluation gate in CI.

## How it works

```
docs (markdown + front matter)
  -> heading-aware chunking with overlap
  -> BM25 index + embeddings (hashing for local dev, OpenAI in production)
  -> hybrid retrieval: both rankings fused with Reciprocal Rank Fusion
  -> access-level filter -> light rerank
  -> guardrails: PII redaction on the question, injection-like sentences removed from context
  -> generation with numbered citations (extractive, OpenAI or Anthropic)
  -> JSON answer or server-sent event stream
```

Design choices worth calling out:

- **Hybrid retrieval.** Keyword search catches exact terms like "grace period" or "366 days"; vectors catch paraphrases. RRF combines them without having to tune score scales.
- **Permission filtering before ranking.** Restricted chunks are never candidates for a public caller, so they can't leak through a citation.
- **Retrieved text is data, not instructions.** Sentences that look like instructions to the model are dropped before the prompt is built. One sample document deliberately contains one, and a test proves it never reaches an answer.
- **Abstain instead of guessing.** Low-scoring or unsupported answers return a fixed "not enough information" reply.
- **Provider-agnostic.** The extractive generator needs no API key, so the whole pipeline runs and tests offline. Set `LLM_PROVIDER=openai` or `anthropic` with a key to use a hosted model with the same grounded prompt.
- **Native fast path.** Vector scoring and top-k selection have an optional C implementation (`native/fastscore.c`) loaded through ctypes, with a NumPy fallback that gives identical results.

## Quality gate

`python -m evals.run_eval` runs a golden question set and fails the build if any metric drops below its threshold:

| Metric | What it checks | Threshold |
| --- | --- | --- |
| retrieval_recall@k | expected document is in the top k | 0.90 |
| mrr | how high the expected document ranks | 0.70 |
| answer_term_hit | answer contains the expected facts | 0.85 |
| citation_precision | citations point at the right document | 0.85 |
| abstention | unanswerable questions are declined | 1.00 |

## Run it

```bash
make install        # pip install -e ".[dev]"
make native         # optional: build the C scorer
make run            # http://127.0.0.1:8000
make test           # unit and API tests
make eval           # quality gate
bash scripts/smoke.sh
```

### With Docker

```bash
docker compose up --build        # http://127.0.0.1:8000
```

The image is multi-stage: the build stage installs dependencies and compiles the C scorer, the runtime stage has no compiler, runs as a non-root user with a read-only root filesystem, keeps the index on a named volume and reports health through `/health`. Pass `LLM_PROVIDER` and an API key as environment variables to use a hosted model. CI lints the Dockerfile, builds the image, starts it and asks a real question before the job passes.

### API

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/health` | chunk count and active generator |
| POST | `/ask` | `{"question": "...", "access": "public|internal|restricted"}` |
| GET | `/ask/stream?question=...&access=...` | server-sent events: `sources`, tokens, `done` |
| POST | `/admin/reindex` | rebuilds the index from `data/docs` |

### Configuration

| Variable | Default | |
| --- | --- | --- |
| `LLM_PROVIDER` | `extractive` | `openai` or `anthropic` with an API key |
| `EMBEDDING_PROVIDER` | `hashing` | `openai` with `OPENAI_API_KEY` |
| `TOP_K` | `4` | chunks passed to generation |
| `CHUNK_MAX_WORDS` / `CHUNK_OVERLAP_WORDS` | `160` / `30` | chunk size and overlap |

## Project layout

```
app/ingest       loading and chunking
app/retrieval    BM25, embeddings, hybrid search, native scorer bindings
app/generation   grounded prompt and generators
app/guardrails   PII redaction and injection filtering
evals/           golden set and evaluation runner
native/          C scoring library
scripts/         smoke test
```

The sample documents describe a fictional insurer and exist only to exercise the pipeline.

## License

MIT
