from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


@dataclass
class TextBlock:
    text: str
    page_num: int
    source_file: str
    block_index: int = 0


@dataclass
class ParseResult:
    blocks: list[TextBlock] = field(default_factory=list)
    total_pages: int = 0
    source_file: str = ""


def extract_text(pdf_path: str | Path) -> ParseResult:
    pdf_path = Path(pdf_path)
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected .pdf file, got: {pdf_path.suffix}")
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    result = ParseResult(total_pages=len(doc), source_file=pdf_path.name)
    block_idx = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = page.get_text("blocks", sort=True)

        for b in blocks:
            text = b[4].strip() if isinstance(b[4], str) else ""
            if _is_noise(text, page_num, len(doc)):
                continue
            if len(text) < 20:
                continue

            result.blocks.append(TextBlock(
                text=_clean_text(text),
                page_num=page_num + 1,
                source_file=pdf_path.name,
                block_index=block_idx,
            ))
            block_idx += 1

    doc.close()
    return result


def _clean_text(text: str) -> str:
    import re
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        line = line.strip()
        if line:
            cleaned.append(line)
    return re.sub(r"\s+", " ", " ".join(cleaned)).strip()


def _is_noise(text: str, page_num: int, total_pages: int) -> bool:
    stripped = text.strip().lower()
    if not stripped:
        return True
    if stripped.isdigit() and len(stripped) <= 4:
        return True
    noise_patterns = [
        "©", "all rights reserved", "published by", "preprint",
        "page ", "et al.", "arxiv:",
    ]
    if len(stripped) < 40:
        for pattern in noise_patterns:
            if pattern in stripped:
                return True
    return False
