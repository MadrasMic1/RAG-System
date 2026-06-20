"""Loaders that turn raw uploaded files into plain text for chunking."""
from __future__ import annotations

import io
import logging

logger = logging.getLogger(__name__)


def load_txt(content: bytes) -> str:
    return content.decode("utf-8", errors="ignore")


def load_pdf(content: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001 - keep ingesting other pages
            logger.warning("Failed to extract page %s: %s", i, e)
    return "\n\n".join(pages)


def load_docx(content: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(content))
    return "\n\n".join(p.text for p in document.paragraphs if p.text.strip())


LOADERS = {
    ".txt": load_txt,
    ".md": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
}


def load_document(filename: str, content: bytes) -> str:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    loader = LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {list(LOADERS)}")
    return loader(content)
