from pathlib import Path

import pytest

from app.ingest.chunker import chunk_document
from app.ingest.loader import Document, load_documents, parse_document

DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"


def test_front_matter_is_parsed():
    doc = parse_document(DOCS / "eligibility-rules.md")
    assert doc.title == "Plan Eligibility Rules"
    assert doc.access == "internal"
    assert doc.owner == "Underwriting"
    assert not doc.body.startswith("---")


def test_unknown_access_level_is_rejected(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text("---\ntitle: x\naccess: secret\n---\nbody")
    with pytest.raises(ValueError, match="unknown access level"):
        parse_document(bad)


def test_chunks_keep_heading_path():
    doc = parse_document(DOCS / "billing-frequency.md")
    sections = [c.section for c in chunk_document(doc)]
    assert "Billing options > Weekly and bi-weekly plans" in sections
    assert all(c.access == "public" for c in chunk_document(doc))


def test_long_sections_split_with_overlap():
    body = "# Long\n" + " ".join(f"w{i}" for i in range(400))
    doc = Document("long", "Long", "public", "me", "", body)
    chunks = chunk_document(doc, max_words=100, overlap=20)
    assert len(chunks) == 5
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]
    assert chunks[1].section.endswith("(cont.)")


def test_all_sample_docs_load():
    assert {d.doc_id for d in load_documents(DOCS)} == {
        "billing-frequency",
        "claims-process",
        "eligibility-rules",
        "underwriting-exceptions",
    }
