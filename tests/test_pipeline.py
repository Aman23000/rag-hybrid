"""End-to-end tests with deterministic fake models and a fake Claude client.
Real Qdrant code paths run against qdrant-client's in-memory mode."""
from __future__ import annotations

import hashlib
import math
import re
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from app.config import Settings
from app.generate import Generator
from app.ingest.chunker import split_sentences
from app.main import create_app
from app.pipeline import RAGPipeline
from app.store import HybridStore

TOK = re.compile(r"[a-z0-9]+")


def toks(t):
    return TOK.findall(t.lower())


def h(w, mod):
    return int(hashlib.md5(w.encode()).hexdigest(), 16) % mod


class FakeDense:
    dim = 128
    def _v(self, t):
        v = [0.0] * self.dim
        for w in toks(t):
            v[h(w, self.dim)] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1
        return [x / n for x in v]
    def embed_docs(self, texts): return [self._v(t) for t in texts]
    def embed_query(self, t): return self._v(t)


class FakeSparse:
    def _v(self, t):
        d: dict[int, float] = {}
        for w in toks(t):
            d[h(w, 2**20)] = d.get(h(w, 2**20), 0) + 1.0
        return qm.SparseVector(indices=list(d), values=list(d.values()))
    def embed_docs(self, texts): return [self._v(t) for t in texts]
    def embed_query(self, t): return self._v(t)


class FakeReranker:
    def score(self, q, texts):
        qs = set(toks(q))
        return [len(qs & set(toks(t))) - 1.0 for t in texts]


class FakeClaude:
    """Answers by citing the first sentence of search result 0 that shares a word
    with the question; optionally emits a bogus citation to test provenance."""
    def __init__(self, bogus=False):
        self.bogus, self.calls = bogus, []
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        content = kw["messages"][0]["content"]
        results = [b for b in content if b["type"] == "search_result"]
        q = content[-1]["text"]
        qs = set(toks(q)) - {"question", "what", "is", "the", "how", "many", "do", "i"}
        r0 = results[0]
        idx = next((i for i, b in enumerate(r0["content"]) if qs & set(toks(b["text"]))), 0)
        sent = r0["content"][idx]["text"]
        cits = [NS(type="search_result_location", search_result_index=0,
                   start_block_index=idx, end_block_index=idx + 1, cited_text=sent,
                   source=r0["source"], title=r0["title"])]
        if self.bogus:
            cits.append(NS(type="search_result_location", search_result_index=0,
                           start_block_index=0, end_block_index=1,
                           cited_text="Fabricated text that is not in the source.",
                           source=r0["source"], title=r0["title"]))
        blocks = [
            NS(type="text", text="Here is what the documents say:", citations=None),
            NS(type="text", text=f" {sent}", citations=cits),
            NS(type="text", text=" Employees also get free unicorn rides every Friday afternoon.",
               citations=None),
        ]
        return NS(content=blocks, stop_reason="end_turn",
                  usage=NS(input_tokens=100, output_tokens=40))


TRAVEL = b"""# Travel Policy

## Per diem
Employees travelling domestically receive a per diem of $75 per day. International per diem is $110 per day.

## Booking
All flights must be booked through Navan at least 14 days in advance. Economy class is required for flights under 6 hours.
"""

PTO = b"""# PTO Policy

## Accrual
Full-time employees accrue 20 days of paid time off per year. Unused PTO up to 5 days rolls over.
"""

SECRET = b"""# Comp Bands

Engineering level L5 salary band is confidential and stored in Workday.
"""


@pytest.fixture
def setup():
    s = Settings(qdrant_url=":memory:", collection="t", api_key="k",
                 min_rerank_score=0.0, verify_mode="crossencoder", min_support_score=0.0,
                 chunk_target_words=40)
    rr = FakeReranker()
    store = HybridStore(QdrantClient(location=":memory:"), "t", FakeDense(), FakeSparse())
    claude = FakeClaude()
    gen = Generator(claude, "claude-sonnet-5-5", 500, "crossencoder", "", rr, 0.0)
    pipe = RAGPipeline(s, store, rr, gen)
    app = create_app(pipeline=pipe, settings=s)
    with TestClient(app) as c:
        yield c, pipe, claude


H = {"x-api-key": "k"}


def ingest(c, name, data, acl="public"):
    r = c.post("/ingest", headers=H, files={"file": (name, data)},
               data={"source": f"policies/{name}", "acl": acl})
    assert r.status_code == 200, r.text
    return r.json()


def test_sentence_split():
    s = split_sentences("Use e.g. Navan for flights. Version 1.2 is out. Next one!\n\n- bullet a\n- bullet b")
    assert s[0] == "Use e.g. Navan for flights."
    assert "Version 1.2 is out." in s
    assert s[-2:] == ["- bullet a", "- bullet b"]


def test_auth(setup):
    c, *_ = setup
    assert c.post("/query", json={"question": "x y"}).status_code == 401


def test_ingest_idempotent_and_replace(setup):
    c, pipe, _ = setup
    assert ingest(c, "travel.md", TRAVEL)["status"] == "indexed"
    n = pipe.store.count()
    assert ingest(c, "travel.md", TRAVEL)["status"] == "unchanged"
    assert pipe.store.count() == n
    ingest(c, "travel.md", TRAVEL.replace(b"$75", b"$80"))
    assert pipe.store.count() == n          # old chunks replaced, not duplicated


def test_query_cites_and_flags(setup):
    c, _, claude = setup
    ingest(c, "travel.md", TRAVEL)
    ingest(c, "pto.md", PTO)
    r = c.post("/query", headers=H, json={"question": "What is the domestic per diem?",
                                          "debug": True}).json()
    assert not r["abstained"]
    assert r["citations"] and r["citations"][0]["source"] == "policies/travel.md"
    assert "$75" in r["citations"][0]["cited_text"]
    assert r["citations"][0]["provenance_ok"] and r["citations"][0]["supported"]
    assert "[1]" in r["answer"]
    flags = [s["flag"] for s in r["segments"]]
    assert flags == [None, None, "uncited"]  # connective ok, claim cited, unicorn flagged
    assert r["grounding"]["uncited_segments"] == 1
    # Sentence-level blocks were sent to Claude
    sr = [b for b in claude.calls[0]["messages"][0]["content"] if b["type"] == "search_result"]
    assert all(b["citations"] == {"enabled": True} for b in sr)
    assert len(sr[0]["content"]) > 1


def test_bm25_exact_term(setup):
    c, *_ = setup
    ingest(c, "travel.md", TRAVEL)
    ingest(c, "pto.md", PTO)
    r = c.post("/query", headers=H, json={"question": "Navan", "debug": True}).json()
    assert r["debug"]["candidates"][0]["section"].endswith("Booking")


def test_provenance_failure_dropped(setup):
    c, pipe, _ = setup
    pipe.gen.client = FakeClaude(bogus=True)
    ingest(c, "travel.md", TRAVEL)
    r = c.post("/query", headers=H, json={"question": "domestic per diem"}).json()
    bad = [ci for ci in r["citations"] if not ci["provenance_ok"]]
    assert len(bad) == 1 and r["grounding"]["provenance_failures"] == 1
    assert all(bad[0]["ref"] not in s["citation_refs"] for s in r["segments"])


def test_acl_filtering(setup):
    c, *_ = setup
    ingest(c, "comp.md", SECRET, acl="hr")
    r = c.post("/query", headers=H, json={"question": "L5 salary band engineering"}).json()
    assert r["abstained"]                                    # no hr group -> nothing visible
    r = c.post("/query", headers={**H, "x-user-groups": "hr"},
               json={"question": "L5 salary band engineering"}).json()
    assert not r["abstained"] and r["citations"][0]["source"] == "policies/comp.md"


def test_abstain_on_irrelevant(setup):
    c, _, claude = setup
    ingest(c, "pto.md", PTO)
    r = c.post("/query", headers=H, json={"question": "kubernetes ingress certificate rotation"}).json()
    assert r["abstained"] and not claude.calls             # no LLM spend


def test_delete(setup):
    c, pipe, _ = setup
    doc = ingest(c, "pto.md", PTO)
    c.delete(f"/documents/{doc['doc_id']}", headers=H)
    assert pipe.store.count() == 0


def test_llm_judge_mode(setup):
    c, pipe, claude = setup
    ingest(c, "travel.md", TRAVEL)
    real = claude.messages.create

    def create(**kw):
        if kw.get("model") == "judge":
            return NS(content=[NS(type="text", text='Sure: [{"id":0,"supported":false}]')])
        return real(**kw)

    claude.messages = NS(create=create)
    pipe.gen.verify_mode, pipe.gen.verify_model = "llm", "judge"
    r = c.post("/query", headers=H, json={"question": "domestic per diem"}).json()
    assert r["segments"][1]["flag"] == "unsupported"
    assert r["grounding"]["unsupported_segments"] == 1


def test_retrieve_endpoint_no_llm(setup):
    c, _, claude = setup
    ingest(c, "travel.md", TRAVEL)
    ingest(c, "pto.md", PTO)
    r = c.post("/retrieve", headers=H, json={"question": "domestic per diem", "top_k": 3}).json()
    assert not r["would_abstain"]
    assert r["results"][0]["source"] == "policies/travel.md"
    assert "$75" in r["results"][0]["text"]
    r = c.post("/retrieve", headers=H, json={"question": "kubernetes ingress rotation"}).json()
    assert r["would_abstain"]
    assert not claude.calls
