"""Neo4j driver wrapper — connection lifecycle, MERGE upserts, batch insertion.

Responsibilities:
    - Connection lifecycle (connect / close / health check)
    - Uniqueness constraint bootstrap on :Entity(id)
    - MERGE semantics for entity nodes and typed relationships
    - Batch insert with configurable batch size to avoid tx memory pressure

Usage::

    from edgewise.graph.neo4j_client import Neo4jClient

    client = Neo4jClient(uri, user, password)
    client.connect()
    client.ensure_constraints()
    client.upsert_triples(triples)
    client.close()
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from neo4j import GraphDatabase, Driver, Session
from neo4j.exceptions import ServiceUnavailable, AuthError

from edgewise.graph.extractor import Triple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cypher queries
# ---------------------------------------------------------------------------

_CREATE_ENTITY_CONSTRAINT = (
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
    "FOR (e:Entity) REQUIRE e.id IS UNIQUE"
)

_MERGE_ENTITY = """\
MERGE (e:Entity {id: $id})
ON CREATE SET e.name = $name, e.type = $type
ON MATCH  SET e.name = $name, e.type = $type
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _batch(items: list[Any], size: int) -> Iterator[list[Any]]:
    """Yield successive fixed-size slices of *items*."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _entity_id(name: str, entity_type: str) -> str:
    """Deterministic node ID from (normalised name, type) pair."""
    return f"{entity_type}:{name.strip().lower()}"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class Neo4jClient:
    """Wrapper around the official neo4j Python driver for Edgewise graph ops."""

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        batch_size: int = 200,
    ) -> None:
        self._uri = uri
        self._user = user
        self._password = password
        self._batch_size = batch_size
        self._driver: Driver | None = None

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Open the driver connection and verify reachability.

        Raises:
            AuthError:          If credentials are wrong.
            ServiceUnavailable: If Neo4j is unreachable.
        """
        logger.debug("Connecting to Neo4j at %s", self._uri)
        self._driver = GraphDatabase.driver(
            self._uri,
            auth=(self._user, self._password),
        )
        # Eagerly verify connectivity so failures surface here, not on first query
        self._driver.verify_connectivity()
        logger.info("Connected to Neo4j at %s", self._uri)

    def close(self) -> None:
        """Close the driver connection (idempotent)."""
        if self._driver is not None:
            self._driver.close()
            self._driver = None
            logger.debug("Neo4j driver closed")

    def __enter__(self) -> Neo4jClient:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """Return True if Neo4j is reachable and the driver is open.

        Returns:
            bool: True on success, False on any connectivity error.
        """
        try:
            self._require_driver().verify_connectivity()
            return True
        except (ServiceUnavailable, Exception) as exc:
            logger.warning("Neo4j health check failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Schema bootstrap
    # ------------------------------------------------------------------

    def ensure_constraints(self) -> None:
        """Create the uniqueness constraint on :Entity(id) if it doesn't exist."""
        with self._session() as session:
            session.run(_CREATE_ENTITY_CONSTRAINT)
        logger.debug("Entity uniqueness constraint ensured")

    # ------------------------------------------------------------------
    # Upsert operations
    # ------------------------------------------------------------------

    def upsert_triples(self, triples: list[Triple]) -> None:
        """Persist a list of triples into Neo4j using MERGE semantics.

        Entities are upserted first in a batch, then relationships in a
        second batch.  Both use MERGE to guarantee idempotency — running
        the same triples twice produces no duplicates.

        Args:
            triples: Validated :class:`~edgewise.graph.extractor.Triple` objects.
        """
        if not triples:
            return

        entity_rows, rel_rows = _build_rows(triples)

        with self._session() as session:
            self._upsert_entities(session, entity_rows)
            self._upsert_relationships(session, rel_rows)

        logger.debug(
            "Upserted %d entities and %d relationships from %d triples",
            len(entity_rows), len(rel_rows), len(triples),
        )

    def _upsert_entities(self, session: Session, rows: list[dict[str, str]]) -> None:
        for chunk in _batch(rows, self._batch_size):
            session.run(
                "UNWIND $rows AS row " + _MERGE_ENTITY,
                rows=chunk,
            )

    def _upsert_relationships(
        self, session: Session, rows: list[dict[str, Any]]
    ) -> None:
        # Relationships can't use parameterised type names in Cypher, so we
        # group by relation type and issue one query per type.
        by_type: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_type.setdefault(row["relation"], []).append(row)

        for relation, group in by_type.items():
            # Cypher property map syntax uses {key: value} — we use doubled braces
            # in the f-string to produce literal curly braces in the query string.
            cypher = (
                f"UNWIND $rows AS row "
                f"MATCH (src:Entity {{id: row.src_id}}) "
                f"MATCH (dst:Entity {{id: row.dst_id}}) "
                f"MERGE (src)-[r:{relation} {{chunk_id: row.chunk_id}}]->(dst) "
                f"ON CREATE SET r.confidence = row.confidence "
                f"ON MATCH  SET r.confidence = row.confidence"
            )
            for chunk in _batch(group, self._batch_size):
                session.run(cypher, rows=chunk)

    # ------------------------------------------------------------------
    # Query helpers (used by Phase 3 traversal)
    # ------------------------------------------------------------------

    def run_query(self, cypher: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Execute an arbitrary read Cypher query and return rows as dicts.

        Args:
            cypher:     A Cypher read query.
            parameters: Optional parameter bindings.

        Returns:
            List of result rows, each as a plain dict.
        """
        with self._session() as session:
            result = session.run(cypher, parameters or {})
            return [dict(record) for record in result]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_driver(self) -> Driver:
        if self._driver is None:
            raise RuntimeError(
                "Neo4jClient is not connected. Call connect() first."
            )
        return self._driver

    def _session(self) -> Session:
        return self._require_driver().session()


# ---------------------------------------------------------------------------
# Row builders
# ---------------------------------------------------------------------------


def _build_rows(
    triples: list[Triple],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Convert triples into de-duplicated entity rows and relationship rows."""
    seen_entities: set[str] = set()
    entity_rows: list[dict[str, str]] = []
    rel_rows: list[dict[str, Any]] = []

    for t in triples:
        src_id = _entity_id(t.subject, t.subject_type)
        dst_id = _entity_id(t.object, t.object_type)

        if src_id not in seen_entities:
            entity_rows.append({"id": src_id, "name": t.subject, "type": t.subject_type})
            seen_entities.add(src_id)

        if dst_id not in seen_entities:
            entity_rows.append({"id": dst_id, "name": t.object, "type": t.object_type})
            seen_entities.add(dst_id)

        rel_rows.append({
            "src_id": src_id,
            "dst_id": dst_id,
            "relation": t.relation,
            "confidence": t.confidence,
            "chunk_id": t.chunk_id,
        })

    return entity_rows, rel_rows
