"""Wires loading, indexing, retrieval, guardrails and generation together."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from app.config import Settings
from app.generation.generator import (
    NO_ANSWER,
    AnthropicGenerator,
    ExtractiveGenerator,
    Generator,
    OpenAIGenerator,
    build_context,
)
from app.guardrails import redact_pii, strip_injection
from app.ingest.chunker import chunk_document
from app.ingest.loader import load_documents
from app.retrieval.embeddings import Embedder, HashingEmbedder, OpenAIEmbedder
from app.retrieval.hybrid import Hit, HybridRetriever

log = logging.getLogger("rag")


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[dict] = field(default_factory=list)
    latency_ms: int = 0
    dropped_context_lines: int = 0


def make_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "openai" and s.openai_api_key:
        return OpenAIEmbedder(s.openai_api_key, s.openai_embedding_model)
    return HashingEmbedder()


def make_generator(s: Settings) -> Generator:
    if s.llm_provider == "openai" and s.openai_api_key:
        return OpenAIGenerator(s.openai_api_key, s.openai_chat_model)
    if s.llm_provider == "anthropic" and s.anthropic_api_key:
        return AnthropicGenerator(s.anthropic_api_key, s.anthropic_model)
    return ExtractiveGenerator()


class RagPipeline:
    def __init__(self, settings: Settings, rebuild: bool = False) -> None:
        self.s = settings
        self.embedder = make_embedder(settings)
        self.generator = make_generator(settings)
        if settings.index_path.exists() and not rebuild:
            self.retriever = HybridRetriever.load(settings.index_path, self.embedder)
        else:
            self.retriever = self.build_index()

    def build_index(self) -> HybridRetriever:
        docs = load_documents(self.s.docs_dir)
        chunks = [c for d in docs for c in chunk_document(d, self.s.chunk_max_words, self.s.chunk_overlap_words)]
        retriever = HybridRetriever(chunks, self.embedder)
        retriever.save(self.s.index_path)
        log.info("indexed %d documents into %d chunks", len(docs), len(chunks))
        return retriever

    def retrieve(self, question: str, access: str) -> list[Hit]:
        hits = self.retriever.search(question, access=access, k=self.s.top_k)
        return [h for h in hits if h.score >= self.s.min_score]

    def stream(self, question: str, access: str = "public") -> tuple[list[Hit], Iterator[str], int]:
        clean = redact_pii(question)
        hits, dropped = [], 0
        for hit in self.retrieve(clean, access):
            text, n = strip_injection(hit.chunk.text)
            dropped += n
            hits.append(replace(hit, chunk=replace(hit.chunk, text=text)))
        context = build_context(hits)
        if not hits:
            return [], iter([NO_ANSWER]), dropped
        return hits, self.generator.stream(clean, context, hits), dropped

    def ask(self, question: str, access: str = "public") -> Answer:
        start = time.perf_counter()
        hits, tokens, dropped = self.stream(question, access)
        text = "".join(tokens)
        used = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        citations = [
            {
                "n": i,
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "section": h.chunk.section,
                "chunk_id": h.chunk.chunk_id,
            }
            for i, h in enumerate(hits, 1)
            if i in used
        ]
        latency = int((time.perf_counter() - start) * 1000)
        log.info("ask access=%s hits=%d cited=%d latency_ms=%d", access, len(hits), len(citations), latency)
        return Answer(redact_pii(question), text, citations, latency, dropped)
