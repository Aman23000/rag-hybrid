"""Minimal offline eval. Don't tune retrieval settings without it.

Input JSONL, one per line:
  {"question": "...", "expected_sources": ["policies/travel.md"], "answerable": true}

Reports:
  retrieval_recall@k  expected source appears in reranked top-k
  citation_hit        answer cites at least one expected source
  abstain_accuracy    abstains on answerable=false, answers on answerable=true
  mean cited/supported ratio from the grounding block

    python scripts/eval.py eval/questions.jsonl --url http://localhost:8000
"""
import argparse
import json
import os
import statistics

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--groups", default="")
    ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    rec, hit, abst, cited, supp = [], [], [], [], []
    with httpx.Client(base_url=a.url, timeout=180,
                      headers={"x-api-key": a.api_key, "x-user-groups": a.groups}) as c:
        for r in rows:
            out = c.post("/query", json={"question": r["question"], "debug": True}).json()
            exp = set(r.get("expected_sources", []))
            answerable = r.get("answerable", True)
            abst.append(out["abstained"] != answerable)
            if exp:
                cited_sources = {ci["source"] for ci in out["citations"]}
                hit.append(bool(exp & cited_sources))
                top = (out.get("debug") or {}).get("candidates", [])[: a.k]
                rec.append(bool(exp & {t["source"] for t in top}))
            g = out.get("grounding", {})
            if "cited_ratio" in g:
                cited.append(g["cited_ratio"])
                supp.append(g["supported_ratio"])
            print(f"{'ok ' if (not exp or hit[-1]) else 'MISS'} {r['question'][:80]}")

    f = lambda xs: round(statistics.mean(xs), 3) if xs else None
    print(json.dumps({"n": len(rows), f"retrieval_recall@{a.k}": f(rec),
                      "citation_hit": f(hit), "abstain_accuracy": f(abst),
                      "mean_cited_ratio": f(cited), "mean_supported_ratio": f(supp)},
                     indent=2))


if __name__ == "__main__":
    main()
