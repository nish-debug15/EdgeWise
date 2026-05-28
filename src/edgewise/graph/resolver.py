"""Entity resolution — normalization and context-aware merging.

Responsibilities:
    - Basic normalization (lowercase, strip whitespace, remove articles)
    - Context-aware embedding of entities
    - Embedding-based merging (cosine sim > threshold)
    - Merge audit logging

TODO(Phase 2, Week 4): Implement entity resolution.
"""

from __future__ import annotations


def normalize_entity(name: str) -> str:
    """Apply basic normalization to an entity name.

    Lowercase, strip whitespace, remove leading articles (a, an, the).
    """
    raise NotImplementedError("Entity resolution not yet implemented — see Phase 2, Week 4.")
