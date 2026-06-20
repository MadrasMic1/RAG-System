"""Prometheus metrics exposed at /metrics for scraping."""
from prometheus_client import Counter, Histogram

QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds", "End-to-end query latency", buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)
)
QUERY_COUNT = Counter("rag_query_total", "Total queries received", ["cache_hit"])
INGEST_COUNT = Counter("rag_ingest_chunks_total", "Total chunks ingested")
LLM_ERRORS = Counter("rag_llm_errors_total", "Total LLM generation errors")
