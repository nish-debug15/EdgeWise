"""Tests for graph/neo4j_client.py — insert logic, MERGE semantics, duplicate handling."""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest

from edgewise.graph.extractor import Triple
from edgewise.graph.neo4j_client import Neo4jClient, _build_rows, _entity_id


# ---------------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------------


def _make_triple(**overrides: object) -> Triple:
    base = {
        "subject": "PyTorch",
        "subject_type": "LIBRARY",
        "relation": "USES",
        "object": "CUDA",
        "object_type": "FRAMEWORK",
        "confidence": 0.9,
        "chunk_id": "chunk-1",
    }
    base.update(overrides)
    return Triple.model_validate(base)


# ---------------------------------------------------------------------------
# _entity_id helper
# ---------------------------------------------------------------------------


class TestEntityId:
    def test_lowercases_name(self):
        assert _entity_id("PyTorch", "LIBRARY") == "LIBRARY:pytorch"

    def test_strips_whitespace(self):
        assert _entity_id("  React  ", "FRAMEWORK") == "FRAMEWORK:react"

    def test_includes_type_prefix(self):
        eid = _entity_id("Attention", "CONCEPT")
        assert eid.startswith("CONCEPT:")


# ---------------------------------------------------------------------------
# _build_rows helper
# ---------------------------------------------------------------------------


class TestBuildRows:
    def test_produces_entity_and_rel_rows(self):
        triples = [_make_triple()]
        entities, rels = _build_rows(triples)
        assert len(entities) == 2
        assert len(rels) == 1

    def test_deduplicates_shared_entities(self):
        t1 = _make_triple(subject="PyTorch", object="CUDA")
        t2 = _make_triple(subject="PyTorch", object="NumPy", object_type="LIBRARY")
        entities, rels = _build_rows([t1, t2])
        names = [e["name"] for e in entities]
        # PyTorch appears only once
        assert names.count("PyTorch") == 1
        assert len(rels) == 2

    def test_entity_row_fields(self):
        entities, _ = _build_rows([_make_triple()])
        src = next(e for e in entities if e["name"] == "PyTorch")
        assert src["type"] == "LIBRARY"
        assert src["id"] == _entity_id("PyTorch", "LIBRARY")

    def test_rel_row_fields(self):
        _, rels = _build_rows([_make_triple()])
        r = rels[0]
        assert r["relation"] == "USES"
        assert r["confidence"] == 0.9
        assert r["chunk_id"] == "chunk-1"

    def test_empty_triples_returns_empty_rows(self):
        entities, rels = _build_rows([])
        assert entities == []
        assert rels == []


# ---------------------------------------------------------------------------
# Neo4jClient — mocked driver
# ---------------------------------------------------------------------------


def _make_client_with_mock_driver() -> tuple[Neo4jClient, MagicMock]:
    """Return a Neo4jClient with a fully mocked neo4j Driver."""
    client = Neo4jClient("bolt://localhost:7687", "neo4j", "test", batch_size=100)

    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
    # Make session() usable as a plain context manager
    mock_driver.session.return_value = mock_session
    mock_session.__enter__ = MagicMock(return_value=mock_session)
    mock_session.__exit__ = MagicMock(return_value=False)

    client._driver = mock_driver
    return client, mock_session


class TestNeo4jClientConnect:
    @patch("edgewise.graph.neo4j_client.GraphDatabase")
    def test_connect_calls_driver(self, mock_gdb):
        mock_driver = MagicMock()
        mock_gdb.driver.return_value = mock_driver

        client = Neo4jClient("bolt://localhost:7687", "neo4j", "pw")
        client.connect()

        mock_gdb.driver.assert_called_once_with(
            "bolt://localhost:7687", auth=("neo4j", "pw")
        )
        mock_driver.verify_connectivity.assert_called_once()

    def test_require_driver_raises_if_not_connected(self):
        client = Neo4jClient("bolt://localhost:7687", "neo4j", "pw")
        with pytest.raises(RuntimeError, match="not connected"):
            client._require_driver()

    def test_context_manager_calls_connect_and_close(self):
        client = Neo4jClient("bolt://localhost:7687", "neo4j", "pw")
        client.connect = MagicMock()
        client.close = MagicMock()

        with client:
            pass

        client.connect.assert_called_once()
        client.close.assert_called_once()

    def test_close_is_idempotent(self):
        client = Neo4jClient("bolt://localhost:7687", "neo4j", "pw")
        client.close()  # driver is None — should not raise
        client.close()  # second call also safe


class TestNeo4jClientHealthCheck:
    def test_returns_true_when_reachable(self):
        client, _ = _make_client_with_mock_driver()
        client._driver.verify_connectivity = MagicMock()
        assert client.health_check() is True

    def test_returns_false_on_exception(self):
        client, _ = _make_client_with_mock_driver()
        client._driver.verify_connectivity = MagicMock(side_effect=Exception("down"))
        assert client.health_check() is False


class TestNeo4jClientEnsureConstraints:
    def test_runs_constraint_cypher(self):
        client, mock_session = _make_client_with_mock_driver()
        client.ensure_constraints()
        mock_session.run.assert_called_once()
        cypher = mock_session.run.call_args[0][0]
        assert "CONSTRAINT" in cypher
        assert "Entity" in cypher


class TestNeo4jClientUpsertTriples:
    def test_upsert_calls_session_run(self):
        client, mock_session = _make_client_with_mock_driver()
        triples = [_make_triple()]
        client.upsert_triples(triples)
        assert mock_session.run.call_count >= 2  # at least entities + relationships

    def test_empty_triples_skips_session(self):
        client, mock_session = _make_client_with_mock_driver()
        client.upsert_triples([])
        mock_session.run.assert_not_called()

    def test_multiple_relation_types_each_issued(self):
        """Different relation types must each produce a MERGE query."""
        client, mock_session = _make_client_with_mock_driver()
        triples = [
            _make_triple(relation="USES"),
            _make_triple(
                subject="Flask",
                subject_type="FRAMEWORK",
                relation="DEPENDS_ON",
                object="Werkzeug",
                object_type="LIBRARY",
            ),
        ]
        client.upsert_triples(triples)
        cypher_calls = [str(c) for c in mock_session.run.call_args_list]
        assert any("USES" in c for c in cypher_calls)
        assert any("DEPENDS_ON" in c for c in cypher_calls)

    def test_batching_splits_large_inserts(self):
        """With batch_size=2, inserting 5 entities should produce multiple session.run calls."""
        client = Neo4jClient("bolt://localhost:7687", "neo4j", "test", batch_size=2)
        mock_session = MagicMock()
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)
        client._driver = MagicMock()
        client._driver.session.return_value = mock_session

        # 5 distinct entity pairs = 10 entity rows
        triples = [
            _make_triple(subject=f"Lib{i}", object=f"Dep{i}", chunk_id=f"c{i}")
            for i in range(5)
        ]
        client.upsert_triples(triples)
        # With batch_size=2 and 10 entities: ceil(10/2)=5 entity calls + rel calls
        assert mock_session.run.call_count > 3
