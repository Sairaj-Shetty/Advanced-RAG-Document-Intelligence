"""Application configuration (environment-driven, see `.env.example`)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]

CHUNKING_STRATEGIES = ("fixed", "recursive", "structure")
LLM_PROVIDERS = ("auto", "openai", "extractive")
RETRIEVAL_CONFIGS = ("dense", "keyword", "hybrid", "hybrid_rerank")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application ---
    app_env: str = "development"
    log_level: str = "INFO"
    api_key: str = ""
    default_owner: str = "default-user"

    # --- database ---
    database_url: str = f"postgresql+psycopg://rag:rag@localhost:5432/ragdoc"

    # --- storage / vector index ---
    chroma_dir: Path = REPO_ROOT / "data" / "chroma"
    upload_dir: Path = REPO_ROOT / "data" / "uploads"
    max_upload_mb: int = 50

    # --- models ---
    models_dir: Path = REPO_ROOT / "models"
    embedding_model_path: Path = REPO_ROOT / "models" / "embedding"
    reranker_model_path: Path = REPO_ROOT / "models" / "reranker" / "ms-marco-MiniLM-L-6-v2"

    # --- retrieval ---
    embedding_batch_size: int = 32
    dense_top_k: int = 40
    keyword_top_k: int = 40
    rerank_candidates: int = 40
    top_k: int = 8
    min_dense_similarity: float = 0.25
    min_rerank_score: float = 0.10
    rerank_enabled: bool = True

    # --- chunking ---
    chunking_strategy: str = "recursive"
    chunk_size: int = 800
    chunk_overlap: int = 150
    chunk_min_size: int = 100

    # --- generation ---
    llm_provider: str = "auto"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 700
    llm_timeout_seconds: float = 60.0

    # --- conversation ---
    max_history_turns: int = 8

    # --- evaluation ---
    eval_dataset_path: Path = REPO_ROOT / "data" / "eval" / "dataset" / "rag_eval_v1.jsonl"
    eval_results_dir: Path = REPO_ROOT / "data" / "eval" / "results"

    # --- generation context ---
    max_context_chars: int = 6000
    answer_max_sentences: int = 4

    @field_validator("chunking_strategy")
    @classmethod
    def _valid_strategy(cls, v: str) -> str:
        if v not in CHUNKING_STRATEGIES:
            raise ValueError(f"chunking_strategy must be one of {CHUNKING_STRATEGIES}")
        return v

    @field_validator("llm_provider")
    @classmethod
    def _valid_provider(cls, v: str) -> str:
        if v not in LLM_PROVIDERS:
            raise ValueError(f"llm_provider must be one of {LLM_PROVIDERS}")
        return v

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def effective_llm_provider(self) -> str:
        if self.llm_provider == "auto":
            return "openai" if self.openai_api_key else "extractive"
        return self.llm_provider

    def public_dict(self) -> dict:
        """Settings safe to expose via the API (no secrets)."""
        return {
            "app_env": self.app_env,
            "chunking_strategy": self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunk_min_size": self.chunk_min_size,
            "dense_top_k": self.dense_top_k,
            "keyword_top_k": self.keyword_top_k,
            "rerank_candidates": self.rerank_candidates,
            "top_k": self.top_k,
            "min_dense_similarity": self.min_dense_similarity,
            "min_rerank_score": self.min_rerank_score,
            "rerank_enabled": self.rerank_enabled,
            "llm_provider": self.effective_llm_provider,
            "openai_base_url": self.openai_base_url if self.effective_llm_provider == "openai" else None,
            "openai_model": self.openai_model if self.effective_llm_provider == "openai" else None,
            "max_context_chars": self.max_context_chars,
            "max_history_turns": self.max_history_turns,
            "embedding_model": str(self.embedding_model_path),
            "reranker_model": str(self.reranker_model_path),
            "max_upload_mb": self.max_upload_mb,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests that mutate environment variables."""
    get_settings.cache_clear()
