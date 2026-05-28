"""Smoke tests — verify the package installs and basic CLI works."""

from __future__ import annotations

import subprocess
import sys

import edgewise


def test_version_exists():
    """Package should expose a __version__ string."""
    assert hasattr(edgewise, "__version__")
    assert isinstance(edgewise.__version__, str)
    assert edgewise.__version__ == "0.1.0"


def test_cli_help():
    """``python -m edgewise --help`` should exit 0 and show usage."""
    result = subprocess.run(
        [sys.executable, "-m", "edgewise", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "edgewise" in result.stdout.lower()
    assert "ingest" in result.stdout
    assert "query" in result.stdout


def test_cli_version():
    """``python -m edgewise --version`` should print the version."""
    result = subprocess.run(
        [sys.executable, "-m", "edgewise", "--version"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "0.1.0" in result.stdout


def test_config_loads(settings):
    """Settings fixture should produce a valid Settings object."""
    assert settings.neo4j_uri == "bolt://localhost:7687"
    assert settings.chunk_size_tokens == 512
    assert settings.chunk_overlap_tokens == 50
