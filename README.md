# Production RAG System

A retrieval-augmented generation service built entirely on local, open-source
models — no API keys, no external LLM calls. Includes hybrid retrieval,
cross-encoder reranking, and semantic caching.

## Architecture

```
                                  ┌─────────────────┐
                                  │   FastAPI app    │
                                  └────────┬─────────┘
                                           │
                 ┌─────────────────────────┼─────────────────────────┐
                 │                          │                         │
          POST /ingest/*              POST /query              GET /health, /metrics
                 │                          │
                 ▼                          ▼
        ┌─────────────────┐      1. Semantic cache lookup (Qdrant) ──── HIT → return cached answer
        │ chunk + embed     │              │ MISS
        │ store in Qdrant   │              ▼
        │ index in BM25     │      2. Hybrid retrieval
        └─────────────────┘         ├── dense search (Qdrant, cosine)
                                     └── keyword search (BM25)
                                           │  reciprocal rank fusion
                                           ▼
                                     3. Cross-encoder reranking
                                           │  (top candidates → top-k final)
                                           ▼
                                     4. LLM generation (Ollama, local)
                                           │
                                           ▼
                                     5. Write-through to semantic cache
```

**Why these pieces:**
- **Hybrid retrieval (dense + BM25, fused with RRF):** dense embeddings capture
  semantic similarity but can miss exact keyword/ID matches; BM25 catches
  those. Reciprocal Rank Fusion combines both rankings without needing to
  normalize incompatible score scales.
- **Cross-encoder reranking:** dense/BM25 retrieval optimizes for recall over
  the whole corpus; a cross-encoder scores (query, chunk) pairs jointly for
  much higher precision on the smaller candidate set before it gets spent as
  LLM context.
- **Semantic caching:** caches on *meaning*, not exact query string. A new
  query is embedded and matched against previously-answered queries in Qdrant;
  above a similarity threshold (default 0.92) and within TTL, the cached
  answer is returned — skipping retrieval, reranking, and generation
  entirely. This is usually the single biggest cost/latency win in production
  RAG traffic, since real user queries repeat in *intent* far more than in
  exact wording.

## Stack

| Component   | Choice                                      |
|-------------|----------------------------------------------|
| API         | FastAPI                                       |
| Vector DB   | Qdrant (self-hosted)                          |
| Embeddings  | `BAAI/bge-small-en-v1.5` (sentence-transformers, local) |
| Reranker    | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) |
| LLM         | Any Ollama model (default `llama3.1`, local)  |
| Keyword search | `rank_bm25` (in-process, persisted to disk)|

All models run locally — nothing leaves your infrastructure.

## Quickstart (Docker)

```bash
cp .env.example .env
docker compose up --build
```

This brings up Qdrant, Ollama (pulling `llama3.1` automatically), and the API
at `http://localhost:8000`. First boot takes a few minutes while the LLM
model downloads. Swap `OLLAMA_MODEL` in `.env` / `docker-compose.yml` for a
smaller model (e.g. `phi3`, `qwen2.5:3b`) if you want faster startup or are
CPU-constrained.

Check it's healthy:
```bash
curl http://localhost:8000/health
```

## Quickstart (local, no Docker)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Qdrant + Ollama need to be running separately:
docker run -p 6333:6333 qdrant/qdrant
ollama serve &
ollama pull llama3.1

cp .env.example .env
uvicorn app.main:app --reload
```

## Usage

**Ingest a document:**
```bash
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@handbook.pdf"
```

**Ingest raw text:**
```bash
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Our return policy allows...", "source": "policy.txt"}'
```

**Bulk ingest a directory:**
```bash
python scripts/ingest_cli.py ./my-documents/
```

**Query:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the return policy?", "top_k": 4}'
```

**Streaming query:**
```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the return policy?"}'
```

**Cache stats / clear:**
```bash
curl http://localhost:8000/cache/stats
curl -X DELETE http://localhost:8000/cache
```

Interactive API docs: `http://localhost:8000/docs`

## Configuration

All tunables live in `.env` (see `.env.example` and `app/config.py`). Notable
ones:

- `CACHE_SIMILARITY_THRESHOLD` (default `0.92`) — raise it to reduce false
  cache hits (semantically *close but not equivalent* queries getting a wrong
  cached answer), lower it to increase cache hit rate.
- `HYBRID_SEARCH_ENABLED` — disable to fall back to dense-only retrieval.
- `RERANK_ENABLED` — disable to skip the cross-encoder step (faster, less
  precise).
- `TOP_K_DENSE` / `TOP_K_BM25` / `TOP_K_AFTER_FUSION` / `TOP_K_FINAL` — tune
  the retrieval funnel width at each stage.

## Production notes & scaling considerations

- **API keys:** set `API_KEY` in `.env` to require an `X-API-Key` header on
  ingest/query/admin routes. Left blank in dev mode.
- **BM25 at scale:** the current BM25 index is in-process and persisted to a
  pickle file — fine up to roughly hundreds of thousands of chunks. Beyond
  that, migrate keyword search to Qdrant's native sparse-vector support so
  both retrieval paths live in the same store and scale together.
- **Cache correctness:** semantic caching trades a small amount of answer
  staleness/precision for large latency/cost wins. If your documents update
  frequently, lower `CACHE_TTL_SECONDS` or clear the cache on re-ingestion.
- **Observability:** structured JSON logs (with request IDs) go to stdout;
  Prometheus metrics are exposed at `/metrics` (query latency histogram,
  query/cache-hit counters, ingest counters). Wire these into your existing
  log aggregator / Prometheus + Grafana stack.
- **Horizontal scaling:** the API is stateless aside from the BM25 pickle —
  run multiple replicas behind a load balancer, but either share the BM25
  index via a shared volume or migrate to Qdrant sparse vectors first so
  replicas don't diverge.
- **GPU:** set `EMBEDDING_DEVICE=cuda` and `RERANKER_DEVICE=cuda` (and enable
  the GPU block in `docker-compose.yml` for Ollama) if you have one available
  — meaningfully speeds up both embedding and reranking latency.
- **Swapping in hosted models:** the embedding, reranker, and LLM clients are
  isolated behind small classes (`EmbeddingModel`, `Reranker`, `LLMClient`).
  To use a hosted provider instead (e.g. Anthropic/OpenAI for generation, a
  hosted embeddings API), only those three files need to change — the
  pipeline, caching, and retrieval logic are provider-agnostic.

## Project layout

```
app/
  config.py              # all settings, env-driven
  main.py                 # FastAPI app, middleware, startup model preload
  models/schemas.py       # request/response contracts
  core/
    embeddings.py         # local embedding model (sentence-transformers)
    reranker.py            # local cross-encoder reranker
    llm.py                  # Ollama client (generate + streaming, retries)
    vector_store.py        # Qdrant wrapper
    bm25_index.py           # keyword search index
    semantic_cache.py      # cosine-similarity cache over Qdrant
    chunking.py             # recursive text splitter
    document_loader.py     # txt/pdf/docx loaders
  api/
    routes_ingest.py, routes_query.py, routes_admin.py, deps.py
  services/
    rag_pipeline.py        # orchestrates the full query lifecycle
  utils/
    logging_config.py, metrics.py
scripts/ingest_cli.py      # bulk directory ingestion
tests/                      # pytest unit tests (chunking, RRF fusion)
```

## Tests

```bash
pytest tests/ -v
```

Covers chunking (boundary cases, overlap, stable IDs) and the reciprocal
rank fusion logic. Tests that require live Qdrant/Ollama/model weights are
intentionally excluded from the default suite — see `tests/` for unit tests
that run without external services.
