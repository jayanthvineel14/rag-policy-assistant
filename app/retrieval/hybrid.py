"""Hybrid retrieval: BM25 + vector similarity, fused with Reciprocal Rank Fusion,
filtered by the caller's access level, then reranked.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.ingest.chunker import Chunk
from app.ingest.loader import ACCESS_LEVELS
from app.retrieval.bm25 import BM25Index
from app.retrieval.embeddings import Embedder
from app.retrieval.native import scores as vector_scores
from app.retrieval.text import tokenize

RRF_K = 60


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        if not chunks:
            raise ValueError("cannot build an index with no chunks")
        self.chunks = chunks
        self.embedder = embedder
        self.bm25 = BM25Index([f"{c.section} {c.text}" for c in chunks])
        self.vectors = embedder.embed([f"{c.title}. {c.section}. {c.text}" for c in chunks])

    def search(self, query: str, access: str = "public", k: int = 4, candidates: int = 20) -> list[Hit]:
        allowed = ACCESS_LEVELS[access]
        visible = [i for i, c in enumerate(self.chunks) if ACCESS_LEVELS[c.access] <= allowed]
        if not visible:
            return []

        kw = self.bm25.scores(query)
        qv = self.embedder.embed([query])[0]
        sem = vector_scores(self.vectors, qv)

        def ranked(scores) -> list[int]:
            return sorted(visible, key=lambda i: scores[i], reverse=True)[:candidates]

        fused: dict[int, float] = {}
        for ranking in (ranked(kw), ranked(sem)):
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        reranked = sorted(fused, key=lambda i: self._rerank(query, i, fused[i]), reverse=True)
        return [Hit(self.chunks[i], round(fused[i], 4)) for i in reranked[:k]]

    def _rerank(self, query: str, idx: int, base: float) -> float:
        """Light second pass: reward chunks whose section heading or text covers more query terms."""
        q = set(tokenize(query))
        if not q:
            return base
        chunk = self.chunks[idx]
        coverage = len(q & set(tokenize(chunk.text))) / len(q)
        heading = len(q & set(tokenize(chunk.section))) / len(q)
        return base + 0.01 * coverage + 0.005 * heading

    # Persistence keeps startup fast and makes the index inspectable.
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [asdict(c) for c in self.chunks], "vectors": self.vectors.tolist()}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, embedder: Embedder) -> HybridRetriever:
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.chunks = [Chunk(**c) for c in payload["chunks"]]
        obj.embedder = embedder
        obj.bm25 = BM25Index([f"{c.section} {c.text}" for c in obj.chunks])
        obj.vectors = np.array(payload["vectors"], dtype=np.float32)
        return obj
