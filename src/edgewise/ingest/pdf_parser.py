"""PDF text extraction using PyMuPDF (fitz).

Responsibilities:
    - Extract raw text blocks from each page of a PDF
    - Handle multi-column layouts, headers/footers, page numbers
    - Return structured list of text blocks with page metadata

TODO(Phase 1, Week 1, Day 2-3): Implement PDF parsing.
"""

from __future__ import annotations


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text blocks from a PDF file.

    Args:
        pdf_path: Absolute path to the PDF file.

    Returns:
        List of dicts with keys: ``text``, ``page_num``, ``source_file``.
    """
    raise NotImplementedError("PDF parsing not yet implemented — see Phase 1, Day 2-3.")
