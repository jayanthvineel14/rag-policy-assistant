import os
from pathlib import Path

os.environ.setdefault("INDEX_PATH", str(Path(__file__).resolve().parent / ".test-index.json"))

from fastapi.testclient import TestClient

from app.api import app


def test_health_and_ask():
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["chunks"] > 0

        r = client.post("/ask", json={"question": "How long do I have to appeal a declined claim?"})
        assert r.status_code == 200
        body = r.json()
        assert "60 days" in body["answer"]
        assert r.headers["x-request-id"]


def test_validation_rejects_bad_access_level():
    with TestClient(app) as client:
        r = client.post("/ask", json={"question": "anything here", "access": "admin"})
        assert r.status_code == 422


def test_stream_emits_sources_tokens_and_done():
    params = {"question": "What is the claim review time?"}
    with TestClient(app) as client, client.stream("GET", "/ask/stream", params=params) as r:
        text = "".join(r.iter_text())
    assert text.startswith("event: sources")
    assert "event: done" in text
