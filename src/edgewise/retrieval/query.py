"""Query pipeline — embed query, find entry nodes, traverse graph.

TODO(Phase 3, Week 6): Implement query pipeline.
"""

from __future__ import annotations


def query_graph(question: str, top_k: int = 5, max_hops: int = 3) -> dict:
    """Execute a full query against the knowledge graph.

    Args:
        question: Natural language question.
        top_k: Number of entry nodes to consider.
        max_hops: Maximum traversal depth in the graph.

    Returns:
        Dict with keys: ``answer``, ``paths``, ``citations``, ``score``.
    """
    raise NotImplementedError("Query pipeline not yet implemented — see Phase 3, Week 6.")
