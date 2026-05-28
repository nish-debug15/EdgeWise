"""Path scoring — geometric mean confidence scoring for graph paths.

TODO(Phase 3, Week 6): Implement path scoring.
"""

from __future__ import annotations


def score_path(confidences: list[float]) -> float:
    """Calculate the geometric mean of edge confidences along a path.

    Args:
        confidences: List of confidence scores for each edge in the path.

    Returns:
        Geometric mean score: ``(c1 × c2 × ... × cn)^(1/n)``.
    """
    raise NotImplementedError("Path scoring not yet implemented — see Phase 3, Week 6.")
