"""Answer synthesis — LLM prompt assembly and citation tracking.

TODO(Phase 3, Week 7): Implement synthesis with citation tracking.
"""

from __future__ import annotations


def synthesize_answer(question: str, context_chunks: list[dict], graph_paths: list[dict]) -> dict:
    """Generate a cited answer using graph paths and raw context.

    Args:
        question: The user's original question.
        context_chunks: Raw text chunks from the winning paths.
        graph_paths: Scored graph paths with edge metadata.

    Returns:
        Dict with keys: ``answer``, ``citations``.
    """
    raise NotImplementedError("Synthesis not yet implemented — see Phase 3, Week 7.")
