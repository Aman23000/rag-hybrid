# Evaluation

`scripts/eval.py` runs a JSONL question set against a running instance.

```jsonl
{"question": "What is the domestic per diem?", "expected_sources": ["policies/travel.md"], "answerable": true}
{"question": "What is our ingress cert rotation schedule?", "answerable": false}
```

```bash
make eval FILE=eval/my_questions.jsonl
```

## Metrics

| Metric | Meaning |
|---|---|
| `retrieval_recall@k` | an expected source is in the reranked top k |
| `citation_hit` | the answer cites at least one expected source |
| `abstain_accuracy` | says "not found" for unanswerable questions and answers the rest |
| `mean_cited_ratio` | share of answer text that carries a citation |
| `mean_supported_ratio` | share of answer text whose citations passed the support check |

## Tuning order

1. Get `retrieval_recall@8` up first (chunk size, prefetch sizes, embedding model).
   Generation can't fix missing context.
2. Set `MIN_RERANK_SCORE` from the score distribution of answerable vs
   unanswerable questions (`debug: true` returns candidate scores).
3. Compare `VERIFY_MODE=crossencoder` vs `llm` on a few answers with
   deliberately wrong numbers.

## Results

| Config | recall@8 | citation_hit | abstain_acc | supported_ratio |
|---|---|---|---|---|
| _fill in after running on your corpus_ | | | | |
