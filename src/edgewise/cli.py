from __future__ import annotations

import argparse
import sys
from pathlib import Path


def handle_ingest(args: argparse.Namespace) -> None:
    pdf_path = Path(args.file)
    if not pdf_path.exists():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)
    if pdf_path.suffix.lower() != ".pdf":
        print(f"Error: Expected a .pdf file, got: {pdf_path.suffix}", file=sys.stderr)
        sys.exit(1)

    from edgewise.ingest.pipeline import ingest_pdf
    ingest_pdf(pdf_path)


def handle_search(args: argparse.Namespace) -> None:
    from rich.console import Console
    from rich.table import Table

    from edgewise.config import settings
    from edgewise.ingest.embedder import embed_single
    from edgewise.storage.lance_store import LanceStore

    console = Console()
    store = LanceStore(settings.lancedb_path)
    store.connect()

    if store.get_chunk_count() == 0:
        console.print("[yellow]No chunks in database. Ingest a PDF first.[/]")
        return

    query_vec = embed_single(args.query, model_name=settings.embedding_model)
    results = store.search_chunks(query_vec, top_k=args.top_k)

    table = Table(title=f"Top {len(results)} results for: \"{args.query}\"")
    table.add_column("#", style="dim", width=3)
    table.add_column("Score", width=6)
    table.add_column("Source", width=20)
    table.add_column("Page", width=5)
    table.add_column("Text", max_width=80)

    for i, r in enumerate(results, 1):
        text_preview = r["text"][:120].replace("\n", " ") + "..."
        table.add_row(str(i), f"{r['score']:.3f}", r["source_file"], str(r["page_num"]), text_preview)

    console.print(table)


def handle_query(args: argparse.Namespace) -> None:
    print(f"[edgewise] Query: {args.question}")
    print("[edgewise] ⚠ Full query pipeline not yet implemented. Use 'search' for vector similarity.")


def handle_stats(args: argparse.Namespace) -> None:
    from rich.console import Console
    from edgewise.config import settings
    from edgewise.storage.lance_store import LanceStore

    console = Console()
    store = LanceStore(settings.lancedb_path)
    store.connect()

    chunk_count = store.get_chunk_count()
    console.print(f"\n[bold]Edgewise Stats[/]")
    console.print(f"  Chunks in LanceDB: {chunk_count}")
    console.print(f"  LanceDB path: {settings.lancedb_path}\n")


def handle_serve(args: argparse.Namespace) -> None:
    import uvicorn
    uvicorn.run(
        "edgewise.api.routes:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def handle_worker(args: argparse.Namespace) -> None:
    print("[edgewise] ⚠ Celery worker not yet implemented.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="edgewise",
        description="Edgewise — GraphRAG reasoning engine for cross-domain technical research.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {_get_version()}")

    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    p_ingest = subparsers.add_parser("ingest", help="Ingest a PDF document")
    p_ingest.add_argument("file", help="Path to PDF file")
    p_ingest.set_defaults(func=handle_ingest)

    p_search = subparsers.add_parser("search", help="Search chunks by similarity")
    p_search.add_argument("query", help="Search query text")
    p_search.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    p_search.set_defaults(func=handle_search)

    p_query = subparsers.add_parser("query", help="Query the knowledge graph")
    p_query.add_argument("question", help="Natural language question")
    p_query.set_defaults(func=handle_query)

    p_stats = subparsers.add_parser("stats", help="Print database statistics")
    p_stats.set_defaults(func=handle_stats)

    p_serve = subparsers.add_parser("serve", help="Start the API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=handle_serve)

    p_worker = subparsers.add_parser("worker", help="Start the Celery worker")
    p_worker.set_defaults(func=handle_worker)

    args = parser.parse_args(argv)
    args.func(args)


def _get_version() -> str:
    from edgewise import __version__
    return __version__


if __name__ == "__main__":
    main()
