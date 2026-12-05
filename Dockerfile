FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/models
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the ONNX models into the image: no download on cold start, and the
# container works in locked-down networks with no Hugging Face egress.
ARG DENSE_MODEL=BAAI/bge-small-en-v1.5
ARG SPARSE_MODEL=Qdrant/bm25
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-12-v2
RUN python -c "\
from fastembed import TextEmbedding, SparseTextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('${DENSE_MODEL}', cache_dir='/models'); \
SparseTextEmbedding('${SPARSE_MODEL}', cache_dir='/models'); \
TextCrossEncoder('${RERANK_MODEL}', cache_dir='/models')"

COPY app ./app
COPY scripts ./scripts

RUN useradd -r -u 10001 app && chown -R app /app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Each worker loads its own copy of the models (~300 MB). Scale with replicas
# rather than many workers per container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
