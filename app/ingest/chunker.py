"""Structure-aware chunking: split on headings first, then by size with overlap.

Keeping the heading path on every chunk gives the retriever and the citation
a human-readable anchor ("Billing > Weekly plans") instead of a raw offset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingest.loader import Document

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    access: str
    text: str


def _sections(body: str) -> list[tuple[str, str]]:
    path: list[str] = []
    current: list[str] = []
    out: list[tuple[str, str]] = []

    def flush() -> None:
        text = "\n".join(current).strip()
        if text:
            out.append((" > ".join(path) or "Overview", text))
        current.clear()

    for line in body.splitlines():
        match = HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = path[: level - 1] + [match.group(2).strip()]
        else:
            current.append(line)
    flush()
    return out


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if len(words) <= size:
        return [words]
    step = max(1, size - overlap)
    return [words[i : i + size] for i in range(0, len(words) - overlap, step)]


def chunk_document(doc: Document, max_words: int = 160, overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, text in _sections(doc.body):
        for n, window in enumerate(_windows(text.split(), max_words, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=section if n == 0 else f"{section} (cont.)",
                    access=doc.access,
                    text=" ".join(window),
                )
            )
    return chunks
