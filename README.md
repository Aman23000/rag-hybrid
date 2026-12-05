# rag-hybrid

Question answering over internal company docs, with citations that are checked
before they reach the user.

The main idea: retrieval quality comes from mixing keyword and semantic search,
and trust comes from checking citations rather than assuming the model got them
right. Every answer sentence is either backed by a verified quote from a source
document or flagged.

**Stack:** Python 3.12 · FastAPI · Qdrant (dense + BM25 sparse vectors) ·
fastembed (ONNX embeddings + cross-encoder) · Claude Sonnet · Docker Compose

## How a query works

```
question
  ├─ dense search (bge-small)  top 50 ─┐
  └─ BM25 sparse search        top 50 ─┴─ RRF fusion in Qdrant → 30 candidates
                                                     │
                                     cross-encoder rerank → top 8
                                                     │
                     best score too low? ── yes ──▶ "not found" (no LLM call)
                                                     │ no
                         Claude Sonnet, chunks sent as search_result blocks
                                                     │
              citation checks: provenance → uncited claims → claim support
                                                     │
                     answer with [n] markers + per-sentence flags + metrics
```

Ingestion splits documents by heading, packs whole sentences into ~220-word
chunks, and stores both vector types plus an ACL list per chunk in a single
Qdrant collection.

## Running it

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY, API_KEY, QDRANT_API_KEY
make up                       # docker compose; first build pulls ~300 MB of models
make ingest DIR=./my-docs     # or ACL=hr,people-ops for restricted docs
```

```bash
curl -s localhost:8000/query \
  -H "x-api-key: $API_KEY" -H 'content-type: application/json' \
  -d '{"question": "What is the domestic per diem?", "debug": true}' | jq
```

No Anthropic API key? Everything except answer generation still works:
ingestion, `/retrieve`, and the retrieval eval (`make eval-free`) all run on the
local models and cost nothing.

Tests don't need an API key or model downloads (fake models + in-memory Qdrant):

```bash
make install && make test
```

## API

| Endpoint | What it does |
|---|---|
| `POST /ingest` | multipart `file`, optional `source` and `acl`. Unchanged files are skipped; edited files replace their old chunks. |
| `POST /retrieve` | search + rerank only, no Claude call (works without an Anthropic key) |
| `POST /query` | `{question, top_k?, doc_filter?, debug?}`. `x-user-groups` header limits results by ACL. |
| `DELETE /documents/{doc_id}` | remove a document |
| `GET /health` | status + chunk count |

Example response (trimmed):

```json
{
  "answer": "Employees travelling domestically receive a per diem of $75 per day. [1]",
  "citations": [{
    "ref": 1, "source": "policies/travel.md", "section": "Travel Policy > Per diem",
    "cited_text": "Employees travelling domestically receive a per diem of $75 per day.",
    "provenance_ok": true, "supported": true
  }],
  "segments": [{"text": "...", "citation_refs": [1], "flag": null}],
  "grounding": {"cited_ratio": 1.0, "supported_ratio": 1.0, "uncited_segments": 0}
}
```

## Citation checking

Claude's search-result citations guarantee the quoted text came from a block
I sent, but not that the quote supports the sentence it's attached to. So there
are three checks:

1. **Provenance**: each citation is mapped back to the exact sentences of the
   chunk and compared. Mismatches are dropped and counted.
2. **Coverage**: answer sentences that make a claim with no citation are flagged `uncited`.
3. **Support**: `VERIFY_MODE=crossencoder` (fast, but a relevance model, so it
   misses things like a changed number) or `VERIFY_MODE=llm` (Claude Haiku as a
   judge, one batched call per answer, fails closed).

Sentences are sent to Claude as separate blocks so citations point at
sentences instead of whole chunks.

## Project layout

```
app/
  ingest/loaders.py   md / pdf / docx / html / txt → sections
  ingest/chunker.py   section-aware sentence chunking
  models.py           embedder + reranker wrappers (swappable protocols)
  store.py            Qdrant collection, hybrid query, ACL filters
  generate.py         Claude call + citation verification
  pipeline.py         ingest / query orchestration
  main.py             FastAPI app
scripts/              bulk ingest, offline eval
tests/                end-to-end tests with fake models
docs/                 design notes, evaluation
```

More detail: [design decisions](docs/DESIGN.md) · [evaluation](docs/EVALUATION.md)

## Known limitations / TODO

- `x-user-groups` is trusted as sent. It has to be set by an auth gateway from
  verified SSO claims, or replaced with JWT validation, before real use.
- Ingestion is synchronous. A queue worker is needed for large backfills or
  Confluence/Drive connectors.
- Scanned PDFs need OCR (pypdf only reads embedded text).
- Thresholds (`MIN_RERANK_SCORE`, `MIN_SUPPORT_SCORE`) need calibrating per corpus.
- No metrics export yet; timings and token counts are only in the `debug` payload.

## License

MIT
