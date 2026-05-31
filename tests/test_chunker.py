from __future__ import annotations

from edgewise.ingest.chunker import chunk_text_blocks, Chunk


def _make_blocks(texts: list[str], page: int = 1) -> list[dict]:
    return [{"text": t, "page_num": page, "source_file": "test.pdf"} for t in texts]


class TestChunker:
    def test_produces_chunks(self):
        blocks = _make_blocks(["This is a test sentence that should produce at least one chunk. " * 50])
        chunks = chunk_text_blocks(blocks, chunk_size=100, overlap=20)
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_has_uuid(self):
        blocks = _make_blocks(["Hello world. " * 100])
        chunks = chunk_text_blocks(blocks, chunk_size=50, overlap=10)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))  # all unique

    def test_preserves_source_file(self):
        blocks = _make_blocks(["Content. " * 100])
        chunks = chunk_text_blocks(blocks, chunk_size=50, overlap=10)
        assert all(c.source_file == "test.pdf" for c in chunks)

    def test_empty_input(self):
        chunks = chunk_text_blocks([], chunk_size=100, overlap=20)
        assert chunks == []

    def test_overlap_creates_more_chunks(self):
        blocks = _make_blocks(["Word. " * 200])
        no_overlap = chunk_text_blocks(blocks, chunk_size=100, overlap=0)
        with_overlap = chunk_text_blocks(blocks, chunk_size=100, overlap=30)
        assert len(with_overlap) >= len(no_overlap)

    def test_chunk_token_count_respects_limit(self):
        blocks = _make_blocks(["The quick brown fox jumps over the lazy dog. " * 100])
        chunks = chunk_text_blocks(blocks, chunk_size=64, overlap=10)
        for c in chunks:
            assert c.token_count <= 64
