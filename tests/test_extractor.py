"""Tests for graph/extractor.py — triple extraction parsing, validation, normalisation."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from edgewise.graph.extractor import (
    ALLOWED_ENTITY_TYPES,
    ALLOWED_RELATIONS,
    Triple,
    _ExtractionResponse,
    extract_triples,
)


# ---------------------------------------------------------------------------
# Triple model validation
# ---------------------------------------------------------------------------


class TestTripleModel:
    def _valid_data(self, **overrides: object) -> dict:
        base = {
            "subject": "PyTorch",
            "subject_type": "LIBRARY",
            "relation": "USES",
            "object": "CUDA",
            "object_type": "FRAMEWORK",
            "confidence": 0.95,
            "chunk_id": "chunk-001",
        }
        base.update(overrides)
        return base

    def test_valid_triple(self):
        t = Triple.model_validate(self._valid_data())
        assert t.subject == "PyTorch"
        assert t.relation == "USES"
        assert t.confidence == 0.95

    def test_relation_normalised_to_uppercase(self):
        t = Triple.model_validate(self._valid_data(relation="uses"))
        assert t.relation == "USES"

    def test_relation_normalised_with_spaces(self):
        t = Triple.model_validate(self._valid_data(relation="depends on"))
        assert t.relation == "DEPENDS_ON"

    def test_entity_type_normalised_to_uppercase(self):
        t = Triple.model_validate(self._valid_data(subject_type="library"))
        assert t.subject_type == "LIBRARY"

    def test_invalid_entity_type_raises(self):
        with pytest.raises(Exception, match="not allowed"):
            Triple.model_validate(self._valid_data(subject_type="ANIMAL"))

    def test_invalid_relation_raises(self):
        with pytest.raises(Exception, match="not allowed"):
            Triple.model_validate(self._valid_data(relation="HATES"))

    def test_self_referential_triple_raises(self):
        with pytest.raises(Exception, match="Self-referential"):
            Triple.model_validate(self._valid_data(subject="PyTorch", object="PyTorch"))

    def test_self_referential_case_insensitive(self):
        with pytest.raises(Exception, match="Self-referential"):
            Triple.model_validate(self._valid_data(subject="pytorch", object="PyTorch"))

    def test_confidence_default(self):
        data = self._valid_data()
        del data["confidence"]
        t = Triple.model_validate(data)
        assert t.confidence == 1.0

    def test_confidence_out_of_range_raises(self):
        with pytest.raises(Exception):
            Triple.model_validate(self._valid_data(confidence=1.5))

    def test_empty_subject_raises(self):
        with pytest.raises(Exception):
            Triple.model_validate(self._valid_data(subject=""))

    def test_all_allowed_entity_types_pass(self):
        for etype in ALLOWED_ENTITY_TYPES:
            t = Triple.model_validate(self._valid_data(subject_type=etype, object_type=etype))
            assert t.subject_type == etype

    def test_all_allowed_relations_pass(self):
        for rel in ALLOWED_RELATIONS:
            t = Triple.model_validate(self._valid_data(relation=rel))
            assert t.relation == rel


# ---------------------------------------------------------------------------
# Extraction response schema
# ---------------------------------------------------------------------------


class TestExtractionResponse:
    def test_valid_envelope(self):
        data = {
            "triples": [
                {
                    "subject": "React",
                    "subject_type": "FRAMEWORK",
                    "relation": "USES",
                    "object": "JSX",
                    "object_type": "CONCEPT",
                    "confidence": 0.9,
                    "chunk_id": "c1",
                }
            ]
        }
        resp = _ExtractionResponse.model_validate(data)
        assert len(resp.triples) == 1

    def test_empty_triples_list_is_valid(self):
        resp = _ExtractionResponse.model_validate({"triples": []})
        assert resp.triples == []

    def test_missing_triples_key_raises(self):
        with pytest.raises(Exception):
            _ExtractionResponse.model_validate({"data": []})


# ---------------------------------------------------------------------------
# extract_triples — mocked Groq calls
# ---------------------------------------------------------------------------


def _make_groq_response(payload: dict) -> MagicMock:
    """Build a fake Groq completion response."""
    choice = MagicMock()
    choice.message.content = json.dumps(payload)
    response = MagicMock()
    response.choices = [choice]
    return response


VALID_PAYLOAD = {
    "triples": [
        {
            "subject": "Transformer",
            "subject_type": "MODEL",
            "relation": "USES",
            "object": "Attention",
            "object_type": "CONCEPT",
            "confidence": 0.95,
            "chunk_id": "chunk-abc",
        }
    ]
}


class TestExtractTriples:
    @patch("edgewise.graph.extractor.settings")
    @patch("edgewise.graph.extractor.Groq")
    def test_returns_valid_triples(self, mock_groq_cls, mock_settings):
        mock_settings.groq_api_key = "test-key"
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _make_groq_response(VALID_PAYLOAD)

        triples = extract_triples("chunk-abc", "The Transformer model uses Attention mechanisms.")
        assert len(triples) == 1
        assert triples[0].subject == "Transformer"
        assert triples[0].relation == "USES"
        assert triples[0].chunk_id == "chunk-abc"

    @patch("edgewise.graph.extractor.settings")
    @patch("edgewise.graph.extractor.Groq")
    def test_chunk_id_is_injected(self, mock_groq_cls, mock_settings):
        """chunk_id in triple should be overwritten to match the caller's chunk_id."""
        mock_settings.groq_api_key = "test-key"
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client
        payload = dict(VALID_PAYLOAD)
        payload["triples"][0]["chunk_id"] = "wrong-id"
        mock_client.chat.completions.create.return_value = _make_groq_response(payload)

        triples = extract_triples("correct-id", "some text")
        assert triples[0].chunk_id == "correct-id"

    @patch("edgewise.graph.extractor.settings")
    @patch("edgewise.graph.extractor.Groq")
    def test_empty_triples_list_returns_empty(self, mock_groq_cls, mock_settings):
        mock_settings.groq_api_key = "test-key"
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _make_groq_response({"triples": []})

        result = extract_triples("chunk-xyz", "No relationships here.")
        assert result == []

    @patch("edgewise.graph.extractor.settings")
    @patch("edgewise.graph.extractor.Groq")
    def test_invalid_triple_is_skipped_not_aborted(self, mock_groq_cls, mock_settings):
        """One bad triple should be skipped; the valid one should still be returned."""
        mock_settings.groq_api_key = "test-key"
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        payload = {
            "triples": [
                # Bad: unsupported entity type
                {
                    "subject": "Dog",
                    "subject_type": "ANIMAL",
                    "relation": "USES",
                    "object": "Bone",
                    "object_type": "CONCEPT",
                    "confidence": 0.5,
                    "chunk_id": "c1",
                },
                # Good
                {
                    "subject": "PyTorch",
                    "subject_type": "LIBRARY",
                    "relation": "USES",
                    "object": "CUDA",
                    "object_type": "FRAMEWORK",
                    "confidence": 0.9,
                    "chunk_id": "c1",
                },
            ]
        }
        mock_client.chat.completions.create.return_value = _make_groq_response(payload)

        triples = extract_triples("c1", "some text")
        assert len(triples) == 1
        assert triples[0].subject == "PyTorch"

    @patch("edgewise.graph.extractor.settings")
    def test_missing_api_key_raises(self, mock_settings):
        mock_settings.groq_api_key = ""
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            extract_triples("c1", "text")

    @patch("edgewise.graph.extractor.settings")
    @patch("edgewise.graph.extractor.Groq")
    def test_all_retries_exhausted_raises(self, mock_groq_cls, mock_settings):
        mock_settings.groq_api_key = "test-key"
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client
        # Return invalid JSON every time
        choice = MagicMock()
        choice.message.content = "this is not json {"
        mock_response = MagicMock()
        mock_response.choices = [choice]
        mock_client.chat.completions.create.return_value = mock_response

        with pytest.raises(RuntimeError, match="failed.*after"):
            extract_triples("c1", "text", max_retries=2)

    @patch("edgewise.graph.extractor.settings")
    @patch("edgewise.graph.extractor.Groq")
    def test_decommissioned_model_retries_on_fallback(self, mock_groq_cls, mock_settings):
        """A model_decommissioned error on primary should trigger fallback model."""
        mock_settings.groq_api_key = "test-key"
        mock_settings.groq_extraction_model = "primary-model"
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        # First call raises decommission, second (fallback) succeeds
        decommission_exc = Exception("model_decommissioned: model is retired")
        mock_client.chat.completions.create.side_effect = [
            decommission_exc,
            _make_groq_response(VALID_PAYLOAD),
        ]

        triples = extract_triples("chunk-abc", "some text")
        assert len(triples) == 1
        assert mock_client.chat.completions.create.call_count == 2

    @patch("edgewise.graph.extractor.settings")
    @patch("edgewise.graph.extractor.Groq")
    def test_api_exception_retries_then_raises(self, mock_groq_cls, mock_settings):
        mock_settings.groq_api_key = "test-key"
        mock_settings.groq_extraction_model = "test-model"
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("network error")

        with pytest.raises(RuntimeError):
            extract_triples("c1", "text", max_retries=2)
