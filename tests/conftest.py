"""Shared pytest fixtures for Edgewise tests."""

from __future__ import annotations

import pytest

from edgewise.config import Settings


@pytest.fixture()
def settings() -> Settings:
    """Return a Settings instance with test-safe defaults."""
    return Settings(
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="test_password",
        redis_url="redis://localhost:6379/1",  # Use DB 1 for tests
        groq_api_key="test-key",
        lancedb_path="./data/test_lancedb",
    )
