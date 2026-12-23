"""
the one place to config everything

all the retrieval-related knobs (like multi-query, reranking, top-k values,
model names) live here and are sourced from environment variables with sensible
defaults.
"""

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class RAGConfig:
    multi_query_count: int = field(
        default_factory=lambda: _env_int("MULTI_QUERY_COUNT", 3)
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"
        )
    )
    retrieval_top_k: int = field(
        default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 20)
    )
    rerank_top_k: int = field(default_factory=lambda: _env_int("RERANK_TOP_K", 8))

    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_CLUSTER_URL", ""))
    qdrant_api_key: str = field(default_factory=lambda: os.getenv("QDRANT_API_KEY", ""))

    debug: bool = field(default_factory=lambda: _env_bool("RAG_DEBUG", False))

    def __post_init__(self):
        if self.multi_query_count < 1:
            object.__setattr__(self, "multi_query_count", 1)
        if self.retrieval_top_k < 1:
            object.__setattr__(self, "retrieval_top_k", 1)
        if self.rerank_top_k < 1:
            object.__setattr__(self, "rerank_top_k", 1)


def get_config() -> RAGConfig:
    """Return the process-wide RAG configuration (built once)."""
    if not hasattr(get_config, "_cached"):
        get_config._cached = RAGConfig()
    return get_config._cached
