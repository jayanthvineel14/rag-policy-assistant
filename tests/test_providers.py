"""Request and response handling for the hosted generators, using a fake transport."""

import json
from contextlib import contextmanager

import pytest

from app.generation import generator as gen


class FakeResponse:
    def __init__(self, lines):
        self._lines = lines

    def raise_for_status(self):
        return None

    def iter_lines(self):
        yield from self._lines


@pytest.fixture
def capture(monkeypatch):
    calls = {}

    def install(lines):
        @contextmanager
        def fake_stream(method, url, json=None, headers=None, timeout=None):
            calls.update(method=method, url=url, body=json, headers=headers)
            yield FakeResponse(lines)

        monkeypatch.setattr(gen.httpx, "stream", fake_stream)
        return calls

    return install


def test_anthropic_request_and_stream_parsing(capture):
    calls = capture(
        [
            "event: content_block_delta",
            "data: "
            + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Thirty days "}}),
            "data: " + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "[1]"}}),
            "data: " + json.dumps({"type": "message_stop"}),
        ]
    )
    out = "".join(gen.AnthropicGenerator("key", "claude-sonnet-5-5").stream("q", "[1] ctx", []))
    assert out == "Thirty days [1]"
    assert calls["url"] == "https://api.anthropic.com/v1/messages"
    assert calls["headers"]["anthropic-version"] == "2026-10-21"
    assert calls["headers"]["Authorization"] == "Bearer key"
    body = calls["body"]
    assert body["model"] == "claude-sonnet-5-5" and body["stream"] is True
    assert body["system"] == gen.SYSTEM_PROMPT
    assert not {"temperature", "top_p", "top_k"} & body.keys()


def test_openai_request_and_stream_parsing(capture):
    def chunk(text):
        return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})

    calls = capture([chunk("Sixty "), chunk("days [2]"), "data: [DONE]"])
    out = "".join(gen.OpenAIGenerator("key", "gpt-5.4-mini").stream("q", "[1] ctx", []))
    assert out == "Sixty days [2]"
    assert calls["url"] == "https://api.openai.com/v1/chat/completions"
    assert calls["headers"]["Authorization"] == "Bearer key"
    assert calls["body"]["messages"][0] == {"role": "system", "content": gen.SYSTEM_PROMPT}
    assert "temperature" not in calls["body"]
