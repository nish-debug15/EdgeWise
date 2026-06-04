"""Tests for graph/pipeline.py — end-to-end graph build with mocked dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from edgewise.graph.extractor import Triple
from edgewise.graph.pipeline import build_graph_from_chunks
from edgewise.graph.resolver import EntityResolver
from edgewise.ingest.chunker import Chunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(chunk_id: str = "c1", text: str = "PyTorch uses CUDA for GPU acceleration.") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source_file="paper.pdf",
        page_num=1,
        token_count=10,
    )


def _make_triple(
    chunk_id: str = "c1",
    subject: str = "PyTorch",
    object_: str = "CUDA",
) -> Triple:
    return Triple(
        subject=subject,
        subject_type="LIBRARY",
        relation="USES",
        object=object_,
        object_type="FRAMEWORK",
        confidence=0.9,
        chunk_id=chunk_id,
    )


def _make_mock_client() -> MagicMock:
    client = MagicMock()
    client.ensure_constraints = MagicMock()
    client.upsert_triples = MagicMock()
    return client


def _make_identity_resolver() -> EntityResolver:
    """Resolver that maps every entity to itself (no merges)."""
    resolver = EntityResolver()

    def _fake_embed(texts):
        import numpy as np
        # Give each text a unique orthogonal-ish vector so nothing merges
        n = len(texts)
        vecs = []
        for i in range(n):
            v = np.zeros(n + 1, dtype=np.float32)
            v[i] = 1.0
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)

    resolver._embed = _fake_embed  # type: ignore[method-assign]
    return resolver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBuildGraphFromChunks:
    @patch("edgewise.graph.pipeline.extract_triples")
    def test_returns_stats_dict(self, mock_extract):
        mock_extract.return_value = [_make_triple()]
        client = _make_mock_client()

        stats = build_graph_from_chunks(
            [_make_chunk()], client, resolver=_make_identity_resolver()
        )

        assert "chunks_processed" in stats
        assert "raw_triples" in stats
        assert "resolved_triples" in stats
        assert "entities_merged" in stats

    @patch("edgewise.graph.pipeline.extract_triples")
    def test_empty_chunks_returns_zero_triples(self, mock_extract):
        client = _make_mock_client()
        stats = build_graph_from_chunks([], client)
        assert stats["raw_triples"] == 0
        mock_extract.assert_not_called()

    @patch("edgewise.graph.pipeline.extract_triples")
    def test_no_triples_extracted_skips_upsert(self, mock_extract):
        mock_extract.return_value = []
        client = _make_mock_client()
        stats = build_graph_from_chunks([_make_chunk()], client, resolver=_make_identity_resolver())
        client.upsert_triples.assert_not_called()
        assert stats["raw_triples"] == 0

    @patch("edgewise.graph.pipeline.extract_triples")
    def test_upsert_is_called_with_resolved_triples(self, mock_extract):
        mock_extract.return_value = [_make_triple()]
        client = _make_mock_client()
        build_graph_from_chunks([_make_chunk()], client, resolver=_make_identity_resolver())
        client.upsert_triples.assert_called_once()
        upserted = client.upsert_triples.call_args[0][0]
        assert len(upserted) == 1

    @patch("edgewise.graph.pipeline.extract_triples")
    def test_failed_extraction_is_logged_not_raised(self, mock_extract):
        """An exception on one chunk should not abort the whole pipeline."""
        mock_extract.side_effect = RuntimeError("API error")
        client = _make_mock_client()
        # Should not raise
        stats = build_graph_from_chunks([_make_chunk()], client)
        assert stats["chunks_processed"] == 1
        assert stats["raw_triples"] == 0

    @patch("edgewise.graph.pipeline.extract_triples")
    def test_multiple_chunks_all_processed(self, mock_extract):
        mock_extract.side_effect = [
            [_make_triple("c1", "PyTorch", "CUDA")],
            [_make_triple("c2", "Flask", "Python")],
        ]
        client = _make_mock_client()
        stats = build_graph_from_chunks(
            [_make_chunk("c1"), _make_chunk("c2")],
            client,
            resolver=_make_identity_resolver(),
        )
        assert stats["chunks_processed"] == 2
        assert stats["raw_triples"] == 2

    @patch("edgewise.graph.pipeline.extract_triples")
    def test_self_referential_after_merge_is_dropped(self, mock_extract):
        """Triples whose subject==object after entity merging must be dropped."""
        # Resolver that merges everything to the same canonical name
        resolver = EntityResolver()

        def _always_same(texts):
            import numpy as np
            return np.ones((len(texts), 4), dtype=np.float32)  # all identical → all merged

        resolver._embed = _always_same  # type: ignore[method-assign]

        # Both triples refer to the same conceptual entity under different names
        mock_extract.return_value = [
            Triple(
                subject="React",
                subject_type="FRAMEWORK",
                relation="USES",
                object="ReactJS",
                object_type="FRAMEWORK",
                confidence=0.8,
                chunk_id="c1",
            )
        ]
        client = _make_mock_client()
        stats = build_graph_from_chunks([_make_chunk()], client, resolver=resolver)
        # The post-merge triple becomes React→React, which should be dropped
        upserted = client.upsert_triples.call_args
        if upserted is not None:
            triples_passed = upserted[0][0]
            for t in triples_passed:
                assert t.subject.strip().lower() != t.object.strip().lower()

    @patch("edgewise.graph.pipeline.extract_triples")
    def test_ensure_constraints_always_called(self, mock_extract):
        mock_extract.return_value = []
        client = _make_mock_client()
        build_graph_from_chunks([_make_chunk()], client, resolver=_make_identity_resolver())
        client.ensure_constraints.assert_called_once()
