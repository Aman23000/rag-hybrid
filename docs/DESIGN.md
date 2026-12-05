# Design decisions

Notes on the choices that mattered and what I'd reconsider.

## Qdrant over Chroma

Qdrant stores dense and sparse vectors in the same collection and does the RRF
fusion server-side via the Query API (`prefetch` + `FusionQuery`). ACL and doc
filters are payload filters applied inside both prefetches, so restricted chunks
never enter the candidate set.

With Chroma, BM25 would have to live somewhere else (usually `rank_bm25` in the
API process). That index has to be rebuilt on every ingest, isn't persisted,
and drifts between replicas.

*When Chroma would be fine:* a single-team pilot under ~100k chunks with one
API instance.

## BM25 as sparse vectors

Documents are encoded with fastembed's `Qdrant/bm25` model, and the collection
uses `Modifier.IDF`, so IDF is computed by Qdrant at query time and stays
correct as documents are added or removed.

Qdrant 1.20 added BM25 scoring directly on a full-text index. That would remove
the client-side sparse model and is worth trying; I kept the sparse-vector
approach because it's what the tests cover.

## RRF instead of weighted score blending

Cosine similarity and BM25 scores live on different scales, so a weighted sum
needs per-corpus calibration. RRF only uses ranks. Its job here is to produce a
good candidate list; the cross-encoder does the final ordering.

## Sentence-level citation blocks

Claude cites whole content blocks in `search_result` results. Sending one block
per chunk gives chunk-level citations, which aren't very useful to a reader.
One block per sentence makes `cited_text` a sentence or two.

## Citation verification

| Check | Catches | Misses |
|---|---|---|
| Provenance | citations that don't match what was sent | quote exists but doesn't support the claim |
| Coverage | claims with no citation | false claims that happen to be cited |
| Support (cross-encoder) | claims unrelated to the quote | changed numbers, overreach |
| Support (LLM judge) | most of the above | costs an extra call; judge can be wrong too |

A real bug came out of the provenance tests: citations were deduplicated by
`(chunk, start, end)`, so a fabricated citation pointing at the same span as a
valid one got merged into the valid one and never flagged. Provenance status is
now part of the dedupe key.

## Abstaining before generation

If the best reranked chunk is below `MIN_RERANK_SCORE`, the API returns "not
found" without calling Claude. That saves tokens and removes the main way the
model ends up answering from general knowledge.

## Chunking

- Split by heading first, so a chunk never mixes two sections.
- Pack whole sentences to ~220 words with 2 sentences of overlap.
- Prepend `Title > Section` to the text that gets embedded (not to what's cited).
- Chunk IDs are `uuid5(doc_id, content_hash, index)`, so re-ingesting is idempotent.

220 words is a starting point, not a tuned value.

## Models

All three local models (bge-small, BM25, MiniLM cross-encoder) run on ONNX via
fastembed: no PyTorch, smaller image, faster cold start. They're baked into the
Docker image so the container doesn't need Hugging Face access at runtime.

`bge-small` is small and English-only. On jargon-heavy or multilingual docs a
hosted embedding model or `bge-m3` would probably do better. The embedder is a
protocol, so swapping it is one class plus an eval run.
