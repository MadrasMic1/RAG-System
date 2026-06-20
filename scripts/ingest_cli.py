"""
Bulk-ingest every file in a directory.

Usage:
    python scripts/ingest_cli.py /path/to/docs
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.chunking import chunk_text  # noqa: E402
from app.core.document_loader import load_document  # noqa: E402
from app.services.rag_pipeline import RAGPipeline  # noqa: E402

SUPPORTED = {".txt", ".md", ".pdf", ".docx"}


def main(directory: str) -> None:
    pipeline = RAGPipeline()
    path = Path(directory)
    files = [p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED]

    if not files:
        print(f"No supported files found in {directory} (looking for {SUPPORTED})")
        return

    total_chunks = 0
    for f in files:
        try:
            text = load_document(f.name, f.read_bytes())
            chunks = chunk_text(text, source=f.name, metadata={"path": str(f)})
            if not chunks:
                print(f"  skipped (empty): {f.name}")
                continue
            n = pipeline.ingest_chunks(chunks)
            total_chunks += n
            print(f"  ingested {n:>4} chunks: {f.name}")
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED: {f.name} -> {e}")

    print(f"\nDone. {total_chunks} total chunks ingested from {len(files)} files.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
