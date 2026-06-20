"""
Recursive character-based chunking with overlap. Splits on paragraph -> sentence
-> word boundaries in priority order so chunks stay semantically coherent
instead of cutting mid-sentence.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from app.config import get_settings

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    chunk_index: int
    metadata: dict


def _split_text(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0]
    remaining_separators = separators[1:]

    if sep == "":
        # last resort: hard split
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    chunks: list[str] = []
    current = ""

    for part in parts:
        candidate = current + sep + part if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                # part itself is too big, recurse with the next-finer separator
                chunks.extend(_split_text(part, chunk_size, remaining_separators))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)
    return chunks


def _add_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    overlapped = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_tail = chunks[i - 1][-overlap:]
        overlapped.append(prev_tail + chunks[i])
    return overlapped


def chunk_text(text: str, source: str, metadata: dict | None = None) -> list[Chunk]:
    settings = get_settings()
    metadata = metadata or {}
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []

    raw_chunks = _split_text(text, settings.chunk_size, _SEPARATORS)
    raw_chunks = _add_overlap(raw_chunks, settings.chunk_overlap)

    result = []
    for i, c in enumerate(raw_chunks):
        c = c.strip()
        if not c:
            continue
        chunk_id = hashlib.sha256(f"{source}-{i}-{c[:50]}".encode()).hexdigest()[:24]
        result.append(Chunk(chunk_id=chunk_id, text=c, source=source, chunk_index=i, metadata=metadata))
    return result
