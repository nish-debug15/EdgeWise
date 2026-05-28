"""LLM-driven structured triple extraction via Groq API.

Responsibilities:
    - Build prompt templates for triple extraction
    - Call Groq (Llama-3-70B) with JSON schema enforcement
    - Validate responses with Pydantic models
    - Handle retries for malformed responses

TODO(Phase 2, Week 3): Implement triple extraction.
"""

from __future__ import annotations

from pydantic import BaseModel


class Triple(BaseModel):
    """A single extracted (subject, relation, object) triple."""

    subject: str
    relation: str
    object: str
    source_chunk_id: str
    confidence: float = 1.0


def extract_triples(chunk_id: str, chunk_text: str) -> list[Triple]:
    """Extract knowledge graph triples from a text chunk using Groq.

    Args:
        chunk_id: UUID of the source chunk.
        chunk_text: Raw text content of the chunk.

    Returns:
        List of validated Triple objects.
    """
    raise NotImplementedError("Triple extraction not yet implemented — see Phase 2, Week 3.")
