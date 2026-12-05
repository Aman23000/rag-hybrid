# Evaluation

`scripts/eval.py` runs a JSONL question set against a running instance.

```jsonl
{"question": "What is the domestic per diem?", "expected_sources": ["policies/travel.md"], "answerable": true}
{"question": "What is our ingress cert rotation schedule?", "answerable": false}
```

`expected_sources` must match the `source` used at ingest. With
`scripts/ingest_dir.py` that's the path relative to the ingested folder.

## Two modes

```bash
make eval-free FILE=eval/my_questions.jsonl   # retrieval only: no Claude calls, free
make eval FILE=eval/my_questions.jsonl        # full pipeline, needs ANTHROPIC_API_KEY
```

Retrieval-only mode uses `/retrieve` (hybrid search + rerank) and the same
abstain threshold `/query` uses, so it measures everything up to the LLM call.
Most RAG failures happen there: if the right chunk isn't retrieved, the model
can't cite it.

## Metrics

| Metric | Mode | Meaning |
|---|---|---|
| `retrieval_recall@k` | both | an expected source is in the reranked top k |
| `mrr` | both | 1 / rank of the first expected source |
| `abstain_accuracy` | both | says "not found" for unanswerable questions and answers the rest |
| `citation_hit` | full | the answer cites at least one expected source |
| `mean_cited_ratio` | full | share of answer text that carries a citation |
| `mean_supported_ratio` | full | share of answer text whose citations passed the support check |

## Tuning order

1. Get `retrieval_recall@8` up first (chunk size, prefetch sizes, embedding model).
   Generation can't fix missing context.
2. Set `MIN_RERANK_SCORE` from the score distribution of answerable vs
   unanswerable questions (`debug: true` returns candidate scores).
3. Compare `VERIFY_MODE=crossencoder` vs `llm` on a few answers with
   deliberately wrong numbers.

## Results

Corpus: _describe it, e.g. "FastAPI docs, 120 pages"_ · Questions: _n answerable + m unanswerable_

| Config | Mode | recall@8 | MRR | abstain_acc |
|---|---|---|---|---|
| _fill in from `make eval-free`_ | retrieval-only | | | |
