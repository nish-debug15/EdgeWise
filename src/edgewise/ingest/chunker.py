"""Token-based text chunking.

Responsibilities:
    - Split raw text into fixed-size chunks (default: 512 tokens, 50-token overlap)
    - Assign a UUID to each chunk
    - Preserve source file and page number metadata

TODO(Phase 1, Week 1, Day 3-4): Implement chunking with tiktoken.
"""

from __future__ import annotations


def chunk_text(
    text_blocks: list[dict],
    chunk_size: int = 512,
    overlap: int = 50,
) -> list[dict]:
    """Split text blocks into overlapping token-based chunks.

    Args:
        text_blocks: Output of ``pdf_parser.extract_text_from_pdf``.
        chunk_size: Number of tokens per chunk.
        overlap: Number of overlapping tokens between consecutive chunks.

    Returns:
        List of dicts with keys: ``chunk_id``, ``text``, ``source_file``, ``page_num``.
    """
    raise NotImplementedError("Chunking not yet implemented — see Phase 1, Day 3-4.")
