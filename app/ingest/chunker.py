"""Section-aware sentence packing.

Chunks are lists of sentences, never cut mid-sentence and never crossing a
section boundary. Sentences are also the unit Claude cites, so a citation
points at one or a few sentences instead of a whole chunk.
"""
from __future__ import annotations

import hashlib
import re
import uuid

from app.ingest.loaders import LoadedDoc
from app.schemas import Chunk

# Split on sentence end followed by whitespace + capital/digit/quote, or on blank
# lines / bullet starts. Avoids splitting "e.g. foo" and "v1.2".
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)])\s)")
_ABBREV = re.compile(r"\b(e\.g|i\.e|etc|vs|Mr|Mrs|Dr|Inc|Ltd|No|Fig)\.$", re.I)

NAMESPACE = uuid.UUID("6f1c2a4e-9d1b-4c7a-8a3e-2b5d0f9e7c11")


def split_sentences(text: str) -> list[str]:
    raw = [s.strip() for s in _SENT.split(text) if s and s.strip()]
    out: list[str] = []
    for s in raw:
        s = re.sub(r"[ \t]+", " ", s)
        if out and _ABBREV.search(out[-1]):
            out[-1] = f"{out[-1]} {s}"
        else:
            out.append(s)
    # Hard-wrap pathological "sentences" (tables, logs) so no block is huge.
    final: list[str] = []
    for s in out:
        words = s.split()
        if len(words) <= 80:
            final.append(s)
        else:
            final.extend(" ".join(words[i:i + 60]) for i in range(0, len(words), 60))
    return final


def doc_id_for(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def chunk_document(
    doc: LoadedDoc,
    source: str,
    content_hash: str,
    acl: list[str],
    target_words: int = 220,
    overlap_sentences: int = 2,
) -> list[Chunk]:
    doc_id = doc_id_for(source)
    chunks: list[Chunk] = []

    for section in doc.sections:
        sents = split_sentences(section.text)
        i = 0
        while i < len(sents):
            cur, words = [], 0
            j = i
            while j < len(sents) and (words < target_words or not cur):
                cur.append(sents[j])
                words += len(sents[j].split())
                j += 1
            idx = len(chunks)
            chunks.append(
                Chunk(
                    # Deterministic id: re-ingest overwrites instead of duplicating.
                    chunk_id=str(uuid.uuid5(NAMESPACE, f"{doc_id}:{content_hash}:{idx}")),
                    doc_id=doc_id,
                    title=doc.title,
                    source=source,
                    section=section.heading,
                    sentences=cur,
                    acl=acl,
                    content_hash=content_hash,
                    chunk_index=idx,
                )
            )
            if j >= len(sents):
                break
            i = max(j - overlap_sentences, i + 1)
    return chunks
