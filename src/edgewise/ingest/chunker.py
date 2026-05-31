from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import tiktoken


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_file: str
    page_num: int
    token_count: int = 0


def chunk_text_blocks(
    text_blocks: list[dict],
    chunk_size: int = 512,
    overlap: int = 50,
) -> list[Chunk]:
    full_text = ""
    page_map: list[tuple[int, int, int]] = []  # (start_char, end_char, page_num)

    for block in text_blocks:
        start = len(full_text)
        full_text += block["text"] + " "
        end = len(full_text)
        page_map.append((start, end, block["page_num"]))

    if not full_text.strip():
        return []

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(full_text)

    chunks: list[Chunk] = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens).strip()

        if not chunk_text:
            start += chunk_size - overlap
            continue

        char_start = full_text.find(chunk_text[:50]) if len(chunk_text) >= 50 else 0
        page = _find_page(char_start, page_map)
        source = text_blocks[0]["source_file"] if text_blocks else "unknown"

        chunks.append(Chunk(
            chunk_id=str(uuid.uuid4()),
            text=chunk_text,
            source_file=source,
            page_num=page,
            token_count=len(chunk_tokens),
        ))

        if end >= len(tokens):
            break
        start += chunk_size - overlap

    return chunks


def _find_page(char_pos: int, page_map: list[tuple[int, int, int]]) -> int:
    for start, end, page in page_map:
        if start <= char_pos < end:
            return page
    return page_map[-1][2] if page_map else 1
