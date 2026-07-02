"""LLM-driven structured triple extraction via Groq API.

Responsibilities:
    - Build a strict extraction prompt for Llama-3-70B via Groq
    - Enforce JSON-only output (no markdown, no prose)
    - Validate and normalise every field with Pydantic
    - Retry up to ``max_retries`` times on malformed responses

Usage::

    from edgewise.graph.extractor import extract_triples

    triples = extract_triples(chunk_id="abc-123", chunk_text="PyTorch uses CUDA...")
"""

from __future__ import annotations

import json
import logging
from typing import Any

from groq import Groq
from pydantic import BaseModel, Field, field_validator, model_validator

from edgewise.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model config — read from env, fall back to current stable Groq model.
# Hardcoding caused a silent production breakage when llama3-70b-8192 was
# decommissioned. Always source from settings so a model swap is a config
# change, not a code change.
# ---------------------------------------------------------------------------

_GROQ_MODEL_PRIMARY = settings.groq_extraction_model
_GROQ_MODEL_FALLBACK = "llama-3.1-8b-instant"  # lighter fallback if primary fails

# ---------------------------------------------------------------------------
# Allowed vocabularies
# ---------------------------------------------------------------------------

ALLOWED_ENTITY_TYPES: frozenset[str] = frozenset({
    "MODEL",
    "CONCEPT",
    "LIBRARY",
    "FRAMEWORK",
    "FILE",
    "FUNCTION",
    "CLASS",
    "METHOD",
    "PERSON",
    "ORGANIZATION",
})

ALLOWED_RELATIONS: frozenset[str] = frozenset({
    "IMPLEMENTS",
    "DEPENDS_ON",
    "USES",
    "CALLS",
    "DEFINES",
    "EXTENDS",
    "CONTAINS",
    "REFERENCES",
})

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class Triple(BaseModel):
    """A single validated (subject, relation, object) triple."""

    subject: str = Field(..., min_length=1)
    subject_type: str
    relation: str
    object: str = Field(..., min_length=1)
    object_type: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    chunk_id: str = Field(..., min_length=1)

    @field_validator("subject_type", "object_type", mode="before")
    @classmethod
    def validate_entity_type(cls, v: str) -> str:
        normalised = v.strip().upper()
        if normalised not in ALLOWED_ENTITY_TYPES:
            raise ValueError(
                f"Entity type '{v}' is not allowed. "
                f"Must be one of: {sorted(ALLOWED_ENTITY_TYPES)}"
            )
        return normalised

    @field_validator("relation", mode="before")
    @classmethod
    def validate_relation(cls, v: str) -> str:
        normalised = v.strip().upper().replace(" ", "_").replace("-", "_")
        if normalised not in ALLOWED_RELATIONS:
            raise ValueError(
                f"Relation '{v}' is not allowed. "
                f"Must be one of: {sorted(ALLOWED_RELATIONS)}"
            )
        return normalised

    @model_validator(mode="after")
    def subject_and_object_differ(self) -> Triple:
        if self.subject.strip().lower() == self.object.strip().lower():
            raise ValueError(
                f"Self-referential triple: subject == object == '{self.subject}'"
            )
        return self


class _ExtractionResponse(BaseModel):
    """Wrapper around the raw LLM JSON envelope."""

    triples: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a knowledge graph extraction engine. Your output MUST be valid JSON and nothing else — no markdown, no prose, no code fences.

Given a text chunk, extract factual relationships as triples.

OUTPUT FORMAT (strict JSON):
{
  "triples": [
    {
      "subject": "<entity name>",
      "subject_type": "<one of: MODEL CONCEPT LIBRARY FRAMEWORK FILE FUNCTION CLASS METHOD PERSON ORGANIZATION>",
      "relation": "<one of: IMPLEMENTS DEPENDS_ON USES CALLS DEFINES EXTENDS CONTAINS REFERENCES>",
      "object": "<entity name>",
      "object_type": "<one of: MODEL CONCEPT LIBRARY FRAMEWORK FILE FUNCTION CLASS METHOD PERSON ORGANIZATION>",
      "confidence": <float 0.0–1.0>,
      "chunk_id": "<chunk_id provided>"
    }
  ]
}

Rules:
- Only include triples that are EXPLICITLY stated in the text. Do NOT infer.
- Use exact entity names as they appear, without paraphrasing.
- Subject and object must be different entities.
- If no valid triples exist, return {"triples": []}.
- Confidence reflects how clearly the relationship is stated (1.0 = explicit, 0.7 = strongly implied).
"""


def _build_user_prompt(chunk_id: str, chunk_text: str) -> str:
    return (
        f"chunk_id: {chunk_id}\n\n"
        f"TEXT:\n{chunk_text}\n\n"
        "Extract all knowledge graph triples from the TEXT above. Return only JSON."
    )


# ---------------------------------------------------------------------------
# Core extraction function
# ---------------------------------------------------------------------------


def extract_triples(
    chunk_id: str,
    chunk_text: str,
    model: str | None = None,
    max_retries: int = 3,
    temperature: float = 0.0,
) -> list[Triple]:
    """Extract knowledge graph triples from a text chunk using Groq.

    Calls Groq with a strict JSON prompt and validates every field against
    allowed entity types and relations. Malformed individual triples are
    skipped with a warning rather than aborting the entire batch.

    The model is resolved in this order:
        1. ``model`` argument (explicit override)
        2. ``GROQ_EXTRACTION_MODEL`` env var / settings
        3. ``_GROQ_MODEL_FALLBACK`` constant

    If the primary model returns a ``model_decommissioned`` error, the call
    is retried once on the fallback model before exhausting retries.

    Args:
        chunk_id:    UUID of the source chunk.
        chunk_text:  Raw text content of the chunk.
        model:       Explicit Groq model override (optional).
        max_retries: Number of retries on JSON parse or API failures.
        temperature: Sampling temperature (0 for deterministic).

    Returns:
        List of validated :class:`Triple` objects (may be empty).

    Raises:
        RuntimeError: If all retries are exhausted without a parseable response.
        ValueError:   If ``groq_api_key`` is not configured.
    """
    if not settings.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file or environment."
        )

    active_model = model or _GROQ_MODEL_PRIMARY
    client = Groq(api_key=settings.groq_api_key)
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        logger.debug(
            "Groq extraction attempt %d/%d for chunk %s using %s",
            attempt, max_retries, chunk_id, active_model,
        )

        try:
            response = client.chat.completions.create(
                model=active_model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(chunk_id, chunk_text)},
                ],
                temperature=temperature,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            err_str = str(exc)
            # If primary model is decommissioned, switch to fallback immediately
            if "model_decommissioned" in err_str and active_model != _GROQ_MODEL_FALLBACK:
                logger.warning(
                    "Model '%s' is decommissioned. Switching to fallback '%s'.",
                    active_model, _GROQ_MODEL_FALLBACK,
                )
                active_model = _GROQ_MODEL_FALLBACK
                continue
            logger.warning("Groq API call failed on attempt %d: %s", attempt, exc)
            last_error = exc
            continue

        raw_content = response.choices[0].message.content or ""

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            logger.warning(
                "JSON parse error on attempt %d for chunk %s: %s\nContent: %r",
                attempt, chunk_id, exc, raw_content[:200],
            )
            last_error = exc
            continue

        try:
            envelope = _ExtractionResponse.model_validate(payload)
        except Exception as exc:
            logger.warning(
                "Response schema validation failed on attempt %d: %s", attempt, exc
            )
            last_error = exc
            continue

        # Validate individual triples — skip invalid ones, don't abort
        valid_triples: list[Triple] = []
        for raw_triple in envelope.triples:
            # Inject chunk_id if the model omitted it or got it wrong
            raw_triple["chunk_id"] = chunk_id
            try:
                valid_triples.append(Triple.model_validate(raw_triple))
            except Exception as exc:
                logger.warning("Skipping invalid triple from chunk %s: %s — %r", chunk_id, exc, raw_triple)

        logger.debug(
            "Extracted %d valid triple(s) from %d raw for chunk %s",
            len(valid_triples), len(envelope.triples), chunk_id,
        )
        return valid_triples

    raise RuntimeError(
        f"Triple extraction failed for chunk '{chunk_id}' after {max_retries} attempts. "
        f"Last error: {last_error}"
    )
