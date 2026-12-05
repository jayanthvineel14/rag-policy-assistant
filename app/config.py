"""Runtime settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = field(default_factory=lambda: Path(os.getenv("DOCS_DIR", "data/docs")))
    index_path: Path = field(default_factory=lambda: Path(os.getenv("INDEX_PATH", "data/index.json")))
    llm_provider: str = os.getenv("LLM_PROVIDER", "extractive")  # extractive | openai | anthropic
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "hashing")  # hashing | openai
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-5.4-mini")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    chunk_max_words: int = int(os.getenv("CHUNK_MAX_WORDS", "160"))
    chunk_overlap_words: int = int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    min_score: float = float(os.getenv("MIN_SCORE", "0.02"))


settings = Settings()
