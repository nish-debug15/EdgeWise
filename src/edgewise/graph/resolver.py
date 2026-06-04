"""Entity resolution — normalisation and context-aware embedding-based merging.

Responsibilities:
    - Basic text normalisation (lowercase, strip, collapse whitespace)
    - Cosine similarity comparison using the shared sentence-transformer model
    - Same-type-only comparison to avoid cross-domain false merges
      (e.g. ``Apple (Fruit)`` vs ``Apple (Company)``)
    - Configurable similarity threshold (default 0.92)
    - Batch processing — build canonical name mapping in one pass
    - Merge audit logging

Usage::

    from edgewise.graph.resolver import EntityResolver

    resolver = EntityResolver()
    mapping = resolver.resolve(entities)
    # {"React.js": "React JS", "Fast API": "FastAPI", ...}

    canonical = resolver.apply(raw_name, entity_type)
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from edgewise.ingest.embedder import get_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityCandidate:
    """An entity name paired with its type for resolution."""

    name: str
    entity_type: str


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

_LEADING_ARTICLES = re.compile(r"^\b(a|an|the)\b\s+", re.IGNORECASE)
_MULTI_SPACE = re.compile(r"\s+")


def normalize_entity(name: str) -> str:
    """Apply lightweight text normalisation to an entity name.

    Steps:
        1. Strip leading/trailing whitespace.
        2. Collapse internal whitespace runs.
        3. Remove leading articles (a, an, the).
        4. Lowercase.

    Args:
        name: Raw entity name string.

    Returns:
        Normalised entity name (lowercase, no leading articles, single spaces).
    """
    name = name.strip()
    name = _MULTI_SPACE.sub(" ", name)
    name = _LEADING_ARTICLES.sub("", name)
    return name.lower()


# ---------------------------------------------------------------------------
# Main resolver class
# ---------------------------------------------------------------------------


class EntityResolver:
    """Merge semantically equivalent entity names using embedding similarity.

    Only entities of the **same type** are compared to prevent cross-domain
    false positives (e.g. ``Apple`` the fruit vs ``Apple`` the company).

    The resolver maintains a canonical mapping built incrementally:
    the *first* name seen for a cluster becomes its canonical representative.

    Args:
        threshold:    Cosine similarity threshold above which two entities are
                      considered the same.  Default 0.92.
        model_name:   Sentence-transformer model used for embedding.
    """

    def __init__(
        self,
        threshold: float = 0.92,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self._threshold = threshold
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(
        self,
        entities: list[EntityCandidate],
    ) -> dict[str, str]:
        """Build a canonical mapping for a batch of entity candidates.

        Entities are grouped by type, then within each group, all pairs
        with cosine similarity >= ``threshold`` are merged into a cluster
        whose canonical name is the first member seen.

        Args:
            entities: List of :class:`EntityCandidate` objects.

        Returns:
            Dict mapping every raw entity name to its canonical name.
            Names that are already canonical map to themselves.

        Example::

            {
                "React.js": "React JS",
                "React JS": "React JS",
                "Fast API": "FastAPI",
                "FastAPI": "FastAPI",
            }
        """
        if not entities:
            return {}

        # Group by entity type so we never compare across types
        by_type: dict[str, list[EntityCandidate]] = defaultdict(list)
        for ent in entities:
            by_type[ent.entity_type].append(ent)

        mapping: dict[str, str] = {}

        for entity_type, group in by_type.items():
            names = [e.name for e in group]
            type_mapping = self._resolve_group(names, entity_type)
            mapping.update(type_mapping)

        logger.debug(
            "Resolved %d entities into %d canonical names",
            len(entities),
            len({v for v in mapping.values()}),
        )
        return mapping

    def apply(self, raw_name: str, entity_type: str) -> str:
        """Resolve a single entity against a pre-built mapping.

        Convenience method for post-batch lookup.  If the name isn't in the
        mapping it is returned unchanged.

        Args:
            raw_name:    The entity name as extracted.
            entity_type: The entity type string.

        Returns:
            Canonical entity name.
        """
        mapping = self.resolve([EntityCandidate(name=raw_name, entity_type=entity_type)])
        return mapping.get(raw_name, raw_name)

    # ------------------------------------------------------------------
    # Internal resolution logic
    # ------------------------------------------------------------------

    def _resolve_group(
        self, names: list[str], entity_type: str
    ) -> dict[str, str]:
        """Resolve a list of same-type entity names to canonical names."""
        if len(names) == 1:
            return {names[0]: names[0]}

        norm_names = [normalize_entity(n) for n in names]
        embeddings = self._embed(norm_names)

        # Union-Find to cluster similar entities
        parent = list(range(len(names)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                # Keep the lower index (first-seen) as canonical
                if rx < ry:
                    parent[ry] = rx
                else:
                    parent[rx] = ry

        n = len(names)
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                if sim >= self._threshold:
                    logger.debug(
                        "[%s] Merging '%s' → '%s' (sim=%.4f)",
                        entity_type, names[j], names[i], sim,
                    )
                    union(i, j)

        # Build the name→canonical mapping
        mapping: dict[str, str] = {}
        for i, name in enumerate(names):
            canonical_idx = find(i)
            mapping[name] = names[canonical_idx]

        return mapping

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = get_model(self._model_name)
        return self._model

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of strings, returning a normalised float32 array."""
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.array(vectors, dtype=np.float32)
