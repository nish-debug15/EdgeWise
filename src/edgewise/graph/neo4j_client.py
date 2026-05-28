"""Neo4j driver wrapper — manages connections and Cypher execution.

Responsibilities:
    - Connection lifecycle (connect / close / health check)
    - MERGE queries for entity and edge upserts
    - Batch insert operations
    - Uniqueness constraints on Entity nodes

TODO(Phase 2, Week 3): Implement Neo4j client.
"""

from __future__ import annotations


class Neo4jClient:
    """Wrapper around the neo4j Python driver for graph operations."""

    def __init__(self, uri: str, user: str, password: str) -> None:
        self._uri = uri
        self._user = user
        self._password = password
        self._driver = None

    def connect(self) -> None:
        """Establish connection to Neo4j."""
        raise NotImplementedError("Neo4j client not yet implemented — see Phase 2, Week 3.")

    def close(self) -> None:
        """Close the driver connection."""
        if self._driver is not None:
            self._driver.close()

    def health_check(self) -> bool:
        """Return True if Neo4j is reachable."""
        raise NotImplementedError("Neo4j client not yet implemented — see Phase 2, Week 3.")
