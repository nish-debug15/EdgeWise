"""Edgewise configuration — loads settings from environment / .env file.

All configuration is centralized here via Pydantic Settings so that every
module imports a single ``Settings`` instance instead of reading ``os.environ``
directly.

Usage:
    from edgewise.config import settings
    print(settings.neo4j_uri)
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings, loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Don't fail on unexpected env vars
    )

    # --- Neo4j -----------------------------------------------------------------
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "edgewise_dev_2026"

    # --- Redis -----------------------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"

    # --- Groq ------------------------------------------------------------------
    groq_api_key: str = ""
    groq_extraction_model: str = "llama-3.3-70b-versatile"

    # --- Embedding -------------------------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- LanceDB ---------------------------------------------------------------
    lancedb_path: Path = Path("./data/lancedb")

    # --- Chunking defaults -----------------------------------------------------
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 50

    # --- Entity resolution -----------------------------------------------------
    entity_resolution_threshold: float = 0.92


# Singleton instance — import this in other modules
settings = Settings()
