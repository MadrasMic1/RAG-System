"""
Client for a locally-hosted open-source LLM served via Ollama. Uses async
httpx with bounded retries/backoff so transient model-loading hiccups don't
bubble up as 500s to the API consumer.
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a careful assistant answering questions using ONLY the provided context. "
    "If the context does not contain the answer, say you don't have enough information — "
    "do not make anything up. Cite which source(s) you used by their [source] tag."
)


def build_prompt(query: str, context_chunks: list[dict]) -> str:
    context_block = "\n\n".join(
        f"[source: {c['source']}]\n{c['text']}" for c in context_chunks
    )
    return (
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n\n"
        f"Answer using only the context above:"
    )


class LLMClient:
    _instance: "LLMClient | None" = None

    def __init__(self) -> None:
        self.settings = get_settings()

    @classmethod
    def get(cls) -> "LLMClient":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    async def generate(self, query: str, context_chunks: list[dict]) -> str:
        prompt = build_prompt(query, context_chunks)
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(
                f"{self.settings.ollama_base_url}/api/generate",
                json={
                    "model": self.settings.ollama_model,
                    "prompt": prompt,
                    "system": SYSTEM_PROMPT,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            return resp.json()["response"]

    async def generate_stream(self, query: str, context_chunks: list[dict]) -> AsyncIterator[str]:
        prompt = build_prompt(query, context_chunks)
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            async with client.stream(
                "POST",
                f"{self.settings.ollama_base_url}/api/generate",
                json={
                    "model": self.settings.ollama_model,
                    "prompt": prompt,
                    "system": SYSTEM_PROMPT,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    import json
                    chunk = json.loads(line)
                    if chunk.get("response"):
                        yield chunk["response"]
                    if chunk.get("done"):
                        break

    async def reachable(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.settings.ollama_base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False
