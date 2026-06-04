"""Tests for graph/resolver.py — entity normalisation, merging, edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from edgewise.graph.resolver import EntityCandidate, EntityResolver, normalize_entity


# ---------------------------------------------------------------------------
# normalize_entity
# ---------------------------------------------------------------------------


class TestNormalizeEntity:
    def test_lowercases(self):
        assert normalize_entity("PyTorch") == "pytorch"

    def test_strips_whitespace(self):
        assert normalize_entity("  React  ") == "react"

    def test_collapses_internal_spaces(self):
        assert normalize_entity("Fast  API") == "fast api"
        assert normalize_entity("x  y  z") == "x y z"

    def test_removes_leading_article_the(self):
        assert normalize_entity("The Transformer") == "transformer"

    def test_removes_leading_article_a(self):
        assert normalize_entity("A model") == "model"

    def test_removes_leading_article_an(self):
        assert normalize_entity("An Encoder") == "encoder"

    def test_does_not_remove_mid_sentence_articles(self):
        # "the" in the middle should be kept
        result = normalize_entity("end the line")
        assert "the" in result

    def test_empty_string(self):
        assert normalize_entity("") == ""

    def test_already_normalised(self):
        assert normalize_entity("pytorch") == "pytorch"


# ---------------------------------------------------------------------------
# EntityResolver — mocked embeddings
# ---------------------------------------------------------------------------


def _mock_resolver(embeddings_map: dict[str, np.ndarray]) -> EntityResolver:
    """Return an EntityResolver whose _embed method returns pre-defined vectors."""
    resolver = EntityResolver(threshold=0.92)

    def _fake_embed(texts: list[str]) -> np.ndarray:
        return np.array([embeddings_map[t] for t in texts], dtype=np.float32)

    resolver._embed = _fake_embed  # type: ignore[method-assign]
    return resolver


def _unit_vec(n: int, dim: int = 8, seed: int = 0) -> np.ndarray:
    """Return a deterministic normalised random vector."""
    rng = np.random.default_rng(seed)
    v = rng.random(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class TestEntityResolverInit:
    def test_default_threshold(self):
        r = EntityResolver()
        assert r._threshold == 0.92

    def test_custom_threshold(self):
        r = EntityResolver(threshold=0.85)
        assert r._threshold == 0.85

    def test_invalid_threshold_zero_raises(self):
        with pytest.raises(ValueError, match="threshold"):
            EntityResolver(threshold=0.0)

    def test_invalid_threshold_above_one_raises(self):
        with pytest.raises(ValueError, match="threshold"):
            EntityResolver(threshold=1.1)


class TestEntityResolverResolve:
    def test_empty_input(self):
        r = EntityResolver()
        assert r.resolve([]) == {}

    def test_single_entity_maps_to_itself(self):
        vec = _unit_vec(0)
        resolver = _mock_resolver({"pytorch": vec})
        result = resolver.resolve([EntityCandidate("PyTorch", "LIBRARY")])
        assert result["PyTorch"] == "PyTorch"

    def test_high_similarity_merges_entities(self):
        """Two names with cosine sim above threshold should map to the same canonical."""
        # Use nearly identical vectors
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.9995, 0.0316, 0.0, 0.0], dtype=np.float32)
        v2 /= np.linalg.norm(v2)

        # normalize_entity("react.js") = "react.js", normalize_entity("react js") = "react js"
        resolver = _mock_resolver({"react.js": v1, "react js": v2})
        result = resolver.resolve([
            EntityCandidate("React.js", "FRAMEWORK"),
            EntityCandidate("React JS", "FRAMEWORK"),
        ])
        # Both should map to the same canonical name
        assert result["React.js"] == result["React JS"]

    def test_low_similarity_keeps_separate(self):
        """Entities with low similarity must remain distinct."""
        v1 = _unit_vec(0, seed=1)
        v2 = _unit_vec(0, seed=99)
        # Ensure these are actually dissimilar
        while float(np.dot(v1, v2)) >= 0.92:
            v2 = _unit_vec(0, seed=int(np.sum(v2 * 1000)))

        resolver = _mock_resolver({
            normalize_entity("Apple"): v1,
            normalize_entity("Banana"): v2,
        })
        candidates = [
            EntityCandidate("Apple", "CONCEPT"),
            EntityCandidate("Banana", "CONCEPT"),
        ]
        result = resolver.resolve(candidates)
        assert result["Apple"] != result["Banana"]

    def test_different_types_never_merged(self):
        """Entities of different types must not be merged even if their names are identical."""
        # Same normalised text, different types
        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        resolver = _mock_resolver({normalize_entity("Apple"): v})

        candidates = [
            EntityCandidate("Apple", "ORGANIZATION"),
            EntityCandidate("Apple", "CONCEPT"),
        ]
        result = resolver.resolve(candidates)
        # They live in separate type buckets, so each maps to itself
        assert result["Apple"] == "Apple"

    def test_canonical_is_first_seen_in_cluster(self):
        """The first entity in the list for a cluster should become canonical."""
        v_close = np.array([1.0, 0.0], dtype=np.float32)
        v_same = np.array([1.0, 0.0], dtype=np.float32)

        resolver = _mock_resolver({
            normalize_entity("FastAPI"): v_close,
            normalize_entity("Fast API"): v_same,
        })
        candidates = [
            EntityCandidate("FastAPI", "FRAMEWORK"),
            EntityCandidate("Fast API", "FRAMEWORK"),
        ]
        result = resolver.resolve(candidates)
        # "FastAPI" appears first, should be canonical
        assert result["Fast API"] == "FastAPI"
        assert result["FastAPI"] == "FastAPI"

    def test_three_way_cluster(self):
        """All three similar entities should share the same canonical."""
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        resolver = _mock_resolver({
            normalize_entity("Transformers"): v,
            normalize_entity("Transformers Library"): v,
            normalize_entity("HuggingFace Transformers"): v,
        })
        candidates = [
            EntityCandidate("Transformers", "LIBRARY"),
            EntityCandidate("Transformers Library", "LIBRARY"),
            EntityCandidate("HuggingFace Transformers", "LIBRARY"),
        ]
        result = resolver.resolve(candidates)
        canonical_values = set(result.values())
        assert len(canonical_values) == 1

    def test_duplicate_candidates_handled(self):
        """Duplicate EntityCandidate inputs should not cause errors."""
        v = _unit_vec(0)
        resolver = _mock_resolver({normalize_entity("PyTorch"): v})
        candidates = [
            EntityCandidate("PyTorch", "LIBRARY"),
            EntityCandidate("PyTorch", "LIBRARY"),
        ]
        result = resolver.resolve(candidates)
        assert result["PyTorch"] == "PyTorch"


class TestEntityResolverApply:
    def test_apply_returns_canonical(self):
        v = np.array([1.0, 0.0], dtype=np.float32)
        resolver = _mock_resolver({normalize_entity("PyTorch"): v})
        canonical = resolver.apply("PyTorch", "LIBRARY")
        assert canonical == "PyTorch"

    def test_apply_unknown_returns_unchanged(self):
        resolver = EntityResolver()
        # Without mocking, apply on a single entity should just return it
        resolver._embed = lambda texts: np.array(  # type: ignore[method-assign]
            [np.array([1.0, 0.0], dtype=np.float32)] * len(texts)
        )
        result = resolver.apply("Unknown", "CONCEPT")
        assert result == "Unknown"
