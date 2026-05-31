from __future__ import annotations

import pytest

from edgewise.ingest.pdf_parser import extract_text, _clean_text, _is_noise


class TestCleanText:
    def test_collapses_whitespace(self):
        assert _clean_text("hello   world") == "hello world"

    def test_joins_multiple_lines(self):
        assert _clean_text("line one\nline two\nline three") == "line one line two line three"

    def test_strips_blank_lines(self):
        assert _clean_text("hello\n\n\nworld") == "hello world"


class TestIsNoise:
    def test_empty_string(self):
        assert _is_noise("", 0, 10) is True

    def test_page_number(self):
        assert _is_noise("42", 5, 10) is True

    def test_copyright(self):
        assert _is_noise("© 2024 IEEE", 0, 10) is True

    def test_real_content(self):
        assert _is_noise("The transformer architecture uses self-attention mechanisms", 0, 10) is False


class TestExtractText:
    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            extract_text("/nonexistent/paper.pdf")

    def test_wrong_extension_raises(self):
        with pytest.raises(ValueError, match="Expected .pdf"):
            extract_text("document.txt")
