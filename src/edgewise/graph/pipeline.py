"""Graph ingestion pipeline — orchestrates extraction, resolution, and storage.

This module wires together Phase 2 components:
    1. Extract triples from chunks via :func:`~edgewise.graph.extractor.extract_triples`
    2. Resolve entity names to canonical forms via :class:`~edgewise.graph.resolver.EntityResolver`
    3. Rewrite triple subjects/objects to canonical names
    4. Upsert into Neo4j via :class:`~edgewise.graph.neo4j_client.Neo4jClient`

Usage::

    from edgewise.graph.pipeline import build_graph_from_chunks

    stats = build_graph_from_chunks(chunks, neo4j_client)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from edgewise.graph.extractor import Triple, extract_triples
from edgewise.graph.neo4j_client import Neo4jClient
from edgewise.graph.resolver import EntityCandidate, EntityResolver

if TYPE_CHECKING:
    from edgewise.ingest.chunker import Chunk

logger = logging.getLogger(__name__)


def build_graph_from_chunks(
    chunks: list[Chunk],
    client: Neo4jClient,
    resolver: EntityResolver | None = None,
    extraction_model: str = "llama-3.3-70b-versatile",
) -> dict:
    """Extract and store knowledge graph triples from a list of chunks.

    Args:
        chunks:           Chunks produced by the ingestion pipeline.
        client:           Connected :class:`~edgewise.graph.neo4j_client.Neo4jClient`.
        resolver:         Optional pre-configured :class:`~edgewise.graph.resolver.EntityResolver`.
                          A default instance (threshold=0.92) is used if not provided.
        extraction_model: Groq model name passed to :func:`extract_triples`.

    Returns:
        Dict with keys:
            - ``chunks_processed``: int
            - ``raw_triples``: int
            - ``resolved_triples``: int
            - ``entities_merged``: int
    """
    if resolver is None:
        resolver = EntityResolver()

    client.ensure_constraints()

    all_triples: list[Triple] = []

    for chunk in chunks:
        try:
            triples = extract_triples(
                chunk_id=chunk.chunk_id,
                chunk_text=chunk.text,
                model=extraction_model,
            )
            all_triples.extend(triples)
            logger.debug("Chunk %s → %d triple(s)", chunk.chunk_id, len(triples))
        except Exception as exc:
            logger.error("Failed to extract triples from chunk %s: %s", chunk.chunk_id, exc)

    if not all_triples:
        logger.info("No triples extracted — nothing written to Neo4j")
        return {
            "chunks_processed": len(chunks),
            "raw_triples": 0,
            "resolved_triples": 0,
            "entities_merged": 0,
        }

    # Collect all entities for batch resolution
    candidates = []
    for t in all_triples:
        candidates.append(EntityCandidate(name=t.subject, entity_type=t.subject_type))
        candidates.append(EntityCandidate(name=t.object, entity_type=t.object_type))

    # De-duplicate candidates before passing to resolver
    unique_candidates = list({(c.name, c.entity_type): c for c in candidates}.values())
    mapping = resolver.resolve(unique_candidates)

    entities_merged = sum(1 for raw, canon in mapping.items() if raw != canon)

    # Rewrite triples with canonical entity names
    resolved_triples = [
        Triple(
            subject=mapping.get(t.subject, t.subject),
            subject_type=t.subject_type,
            relation=t.relation,
            object=mapping.get(t.object, t.object),
            object_type=t.object_type,
            confidence=t.confidence,
            chunk_id=t.chunk_id,
        )
        for t in all_triples
        # Drop any triples that became self-referential after merging
        if mapping.get(t.subject, t.subject).strip().lower()
        != mapping.get(t.object, t.object).strip().lower()
    ]

    client.upsert_triples(resolved_triples)

    logger.info(
        "Graph pipeline complete: %d chunks → %d raw triples → %d resolved triples (%d entities merged)",
        len(chunks), len(all_triples), len(resolved_triples), entities_merged,
    )

    return {
        "chunks_processed": len(chunks),
        "raw_triples": len(all_triples),
        "resolved_triples": len(resolved_triples),
        "entities_merged": entities_merged,
    }
