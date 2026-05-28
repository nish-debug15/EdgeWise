"""LanceDB storage wrapper — vector store for chunks and entity embeddings.

Responsibilities:
    - Initialize LanceDB database at configured path
    - Create/manage tables: ``chunks``, ``entities``
    - Insert embeddings with metadata
    - Similarity search (cosine)

TODO(Phase 1, Week 1, Day 4-5): Implement chunk storage and search.
"""

from __future__ import annotations

from pathlib import Path


class LanceStore:
    """Wrapper around LanceDB for vector storage operations."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = db_path
        self._db = None

    def connect(self) -> None:
        """Initialize the LanceDB database connection."""
        raise NotImplementedError("LanceDB store not yet implemented — see Phase 1, Day 4-5.")

    def search(self, query_embedding: list[float], table: str = "chunks", top_k: int = 5) -> list[dict]:
        """Search for similar vectors in the specified table.

        Args:
            query_embedding: Query vector.
            table: Table to search (``chunks`` or ``entities``).
            top_k: Number of results to return.

        Returns:
            List of result dicts with keys: ``id``, ``text``, ``score``, plus metadata.
        """
        raise NotImplementedError("LanceDB store not yet implemented — see Phase 1, Day 4-5.")
