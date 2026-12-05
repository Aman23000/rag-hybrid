"""Minimal offline eval. Don't tune retrieval settings without it.

Input JSONL, one per line:
  {"question": "...", "expected_sources": ["policies/travel.md"], "answerable": true}

Reports:
  retrieval_recall@k  expected source appears in reranked top-k
  mrr                 1/rank of the first expected source (0 if missing)
  abstain_accuracy    abstains on answerable=false, answers on answerable=true
  citation_hit        answer cites an expected source          (full mode only)
  mean cited/supported ratio from the grounding block          (full mode only)

    python scripts/eval.py eval/questions.jsonl                   # full, calls Claude
    python scripts/eval.py eval/questions.jsonl --retrieval-only  # free, no LLM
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
    ap.add_argument("--retrieval-only", action="store_true",
                    help="use /retrieve: no Claude calls, no API cost")
    ap.add_argument("--out", help="write per-question results to this JSON file")
    ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    rec, mrr, hit, abst, cited, supp, per_q = [], [], [], [], [], [], []
    endpoint = "/retrieve" if a.retrieval_only else "/query"

    with httpx.Client(base_url=a.url, timeout=180,
                      headers={"x-api-key": a.api_key, "x-user-groups": a.groups}) as c:
        for r in rows:
            resp = c.post(endpoint, json={"question": r["question"], "top_k": a.k,
                                          "debug": True})
            resp.raise_for_status()
            out = resp.json()
            exp = set(r.get("expected_sources", []))
            answerable = r.get("answerable", True)

            if a.retrieval_only:
                abstained = out["would_abstain"]
                ranked = [x["source"] for x in out["results"]]
            else:
                abstained = out["abstained"]
                ranked = [x["source"] for x in (out.get("debug") or {}).get("candidates", [])][: a.k]
            abst.append(abstained != answerable)

            q = {"question": r["question"], "abstained": abstained, "top_sources": ranked[:3]}
            if exp:
                found = bool(exp & set(ranked))
                rank = next((i + 1 for i, s in enumerate(ranked) if s in exp), None)
                rec.append(found)
                mrr.append(1 / rank if rank else 0.0)
                q.update(found=found, rank=rank)
                if not a.retrieval_only:
                    hit.append(bool(exp & {ci["source"] for ci in out["citations"]}))
            if not a.retrieval_only:
                g = out.get("grounding", {})
                if "cited_ratio" in g:
                    cited.append(g["cited_ratio"])
                    supp.append(g["supported_ratio"])
            per_q.append(q)

            ok = (not exp or q.get("found")) and abstained != answerable
            print(f"{'ok  ' if ok else 'MISS'} {r['question'][:80]}")

    f = lambda xs: round(statistics.mean(xs), 3) if xs else None
    summary = {"n": len(rows), "mode": "retrieval-only" if a.retrieval_only else "full",
               f"retrieval_recall@{a.k}": f(rec), "mrr": f(mrr),
               "abstain_accuracy": f(abst)}
    if not a.retrieval_only:
        summary.update(citation_hit=f(hit), mean_cited_ratio=f(cited),
                       mean_supported_ratio=f(supp))
    print(json.dumps(summary, indent=2))
    if a.out:
        json.dump({"summary": summary, "questions": per_q}, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
