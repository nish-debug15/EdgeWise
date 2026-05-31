from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from edgewise.storage.lance_store import LanceStore


@pytest.fixture()
def tmp_store(tmp_path: Path) -> LanceStore:
    store = LanceStore(tmp_path / "test_lancedb")
    store.connect()
    return store


def _dummy_embeddings(n: int, dim: int = 384) -> np.ndarray:
    rng = np.random.default_rng(42)
    vecs = rng.random((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


class TestLanceStore:
    def test_empty_store(self, tmp_store: LanceStore):
        assert tmp_store.get_chunk_count() == 0
        assert tmp_store.search_chunks(np.zeros(384).tolist()) == []

    def test_insert_and_count(self, tmp_store: LanceStore):
        emb = _dummy_embeddings(3)
        tmp_store.create_chunks_table(
            chunk_ids=["a", "b", "c"],
            texts=["hello", "world", "test"],
            embeddings=emb,
            source_files=["f.pdf"] * 3,
            page_nums=[1, 2, 3],
        )
        assert tmp_store.get_chunk_count() == 3

    def test_search_returns_results(self, tmp_store: LanceStore):
        emb = _dummy_embeddings(5)
        tmp_store.create_chunks_table(
            chunk_ids=["a", "b", "c", "d", "e"],
            texts=["alpha", "beta", "gamma", "delta", "epsilon"],
            embeddings=emb,
            source_files=["f.pdf"] * 5,
            page_nums=[1, 1, 2, 2, 3],
        )
        results = tmp_store.search_chunks(emb[0].tolist(), top_k=3)
        assert len(results) == 3
        assert results[0]["chunk_id"] == "a"  # closest to itself

    def test_append_to_existing_table(self, tmp_store: LanceStore):
        emb1 = _dummy_embeddings(2)
        tmp_store.create_chunks_table(
            chunk_ids=["a", "b"],
            texts=["one", "two"],
            embeddings=emb1,
            source_files=["f1.pdf"] * 2,
            page_nums=[1, 2],
        )
        emb2 = _dummy_embeddings(3)
        tmp_store.create_chunks_table(
            chunk_ids=["c", "d", "e"],
            texts=["three", "four", "five"],
            embeddings=emb2,
            source_files=["f2.pdf"] * 3,
            page_nums=[1, 2, 3],
        )
        assert tmp_store.get_chunk_count() == 5

    def test_get_chunks_by_ids(self, tmp_store: LanceStore):
        emb = _dummy_embeddings(3)
        tmp_store.create_chunks_table(
            chunk_ids=["x1", "x2", "x3"],
            texts=["aaa", "bbb", "ccc"],
            embeddings=emb,
            source_files=["f.pdf"] * 3,
            page_nums=[1, 2, 3],
        )
        found = tmp_store.get_chunks_by_ids(["x1", "x3"])
        assert len(found) == 2
        ids = {r["chunk_id"] for r in found}
        assert ids == {"x1", "x3"}
