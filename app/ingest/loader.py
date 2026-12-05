"""Load markdown documents with a small front-matter header.

Each file may start with:

    ---
    title: Travel Medical Coverage
    access: public            # public | internal | restricted
    owner: Product Team
    updated: 2026-09-14
    ---
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ACCESS_LEVELS = {"public": 0, "internal": 1, "restricted": 2}


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    access: str
    owner: str
    updated: str
    body: str


def parse_document(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        _, header, body = text.split("---", 2)
        for line in header.strip().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.split("#", 1)[0].strip()
    access = meta.get("access", "internal")
    if access not in ACCESS_LEVELS:
        raise ValueError(f"{path.name}: unknown access level '{access}'")
    return Document(
        doc_id=path.stem,
        title=meta.get("title", path.stem.replace("-", " ").title()),
        access=access,
        owner=meta.get("owner", "unknown"),
        updated=meta.get("updated", ""),
        body=body.strip(),
    )


def load_documents(docs_dir: Path) -> list[Document]:
    files = sorted(p for p in docs_dir.glob("*.md") if p.is_file())
    return [parse_document(p) for p in files]
