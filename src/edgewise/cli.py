"""Edgewise CLI — subcommand dispatcher.

Usage:
    python -m edgewise ingest <path>       Ingest a PDF into the knowledge graph
    python -m edgewise query "<question>"   Query the knowledge graph
    python -m edgewise stats               Print graph statistics
    python -m edgewise serve               Start the FastAPI server
    python -m edgewise worker              Start the Celery worker
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Subcommand handlers — heavy imports are deferred to keep `--help` fast
# ---------------------------------------------------------------------------


def handle_ingest(args: argparse.Namespace) -> None:
    """Ingest a PDF document into the knowledge graph."""
    pdf_path = Path(args.file)
    if not pdf_path.exists():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)
    if pdf_path.suffix.lower() != ".pdf":
        print(f"Error: Expected a .pdf file, got: {pdf_path.suffix}", file=sys.stderr)
        sys.exit(1)

    print(f"[edgewise] Ingesting: {pdf_path.resolve()}")
    # TODO(Phase 1, Week 1): Wire up the ingestion pipeline
    print("[edgewise] ⚠ Ingestion pipeline not yet implemented.")


def handle_query(args: argparse.Namespace) -> None:
    """Query the knowledge graph and return an answer with citations."""
    question = args.question
    print(f"[edgewise] Query: {question}")
    # TODO(Phase 3): Wire up query → retrieval → synthesis pipeline
    print("[edgewise] ⚠ Query pipeline not yet implemented.")


def handle_stats(args: argparse.Namespace) -> None:
    """Print knowledge graph statistics."""
    # TODO(Phase 2, Week 5): Implement graph statistics dashboard
    print("[edgewise] ⚠ Stats dashboard not yet implemented.")


def handle_serve(args: argparse.Namespace) -> None:
    """Start the FastAPI development server."""
    import uvicorn

    print(f"[edgewise] Starting API server on {args.host}:{args.port}")
    uvicorn.run(
        "edgewise.api.routes:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def handle_worker(args: argparse.Namespace) -> None:
    """Start the Celery background worker."""
    # TODO(Phase 2): Wire up Celery worker
    print("[edgewise] ⚠ Celery worker not yet implemented.")


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch to the appropriate handler."""
    parser = argparse.ArgumentParser(
        prog="edgewise",
        description="Edgewise — GraphRAG reasoning engine for cross-domain technical research.",
    )
    parser.add_argument(
        "-V", "--version",
        action="version",
        version=f"%(prog)s {_get_version()}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # --- ingest ---
    p_ingest = subparsers.add_parser("ingest", help="Ingest a PDF document")
    p_ingest.add_argument("file", help="Path to PDF file")
    p_ingest.set_defaults(func=handle_ingest)

    # --- query ---
    p_query = subparsers.add_parser("query", help="Query the knowledge graph")
    p_query.add_argument("question", help="Natural language question")
    p_query.set_defaults(func=handle_query)

    # --- stats ---
    p_stats = subparsers.add_parser("stats", help="Print graph statistics")
    p_stats.set_defaults(func=handle_stats)

    # --- serve ---
    p_serve = subparsers.add_parser("serve", help="Start the API server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    p_serve.set_defaults(func=handle_serve)

    # --- worker ---
    p_worker = subparsers.add_parser("worker", help="Start the Celery worker")
    p_worker.set_defaults(func=handle_worker)

    args = parser.parse_args(argv)
    args.func(args)


def _get_version() -> str:
    """Return the package version string."""
    from edgewise import __version__

    return __version__


if __name__ == "__main__":
    main()
