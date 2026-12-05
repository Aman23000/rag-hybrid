from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str = ""
    sentences: list[str]                  # citation granularity = one sentence
    acl: list[str] = Field(default_factory=lambda: ["public"])
    content_hash: str = ""
    chunk_index: int = 0

    @property
    def text(self) -> str:
        return " ".join(self.sentences)

    @property
    def embed_text(self) -> str:
        # Heading path gives the chunk context it loses when cut out of the doc.
        prefix = f"{self.title}"
        if self.section:
            prefix += f" > {self.section}"
        return f"{prefix}\n\n{self.text}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    fused_score: float
    rerank_score: float | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_filter: list[str] | None = None   # restrict to doc_ids
    debug: bool = False


class Citation(BaseModel):
    ref: int                              # [n] marker in the answer
    doc_id: str
    chunk_id: str
    title: str
    source: str
    section: str
    cited_text: str
    provenance_ok: bool                   # cited text really is in that chunk
    support_score: float | None = None
    supported: bool | None = None         # claim is backed by cited text


class Segment(BaseModel):
    text: str
    citation_refs: list[int] = []
    flag: str | None = None               # "uncited" | "unsupported"


class QueryResponse(BaseModel):
    answer: str                           # markdown with [n] markers
    segments: list[Segment]
    citations: list[Citation]
    abstained: bool = False
    grounding: dict = {}
    debug: dict | None = None


class RetrieveResponse(BaseModel):
    would_abstain: bool                   # what /query would do, without the LLM call
    results: list[dict]                   # reranked top-k with text
    candidates: list[dict] | None = None  # full reranked list when debug=true
    timings: dict = {}


class IngestResult(BaseModel):
    doc_id: str
    source: str
    status: str                           # "indexed" | "unchanged" | "empty"
    chunks: int
