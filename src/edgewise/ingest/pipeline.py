from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from edgewise.config import settings
from edgewise.ingest.pdf_parser import extract_text
from edgewise.ingest.chunker import chunk_text_blocks
from edgewise.ingest.embedder import embed_texts
from edgewise.storage.lance_store import LanceStore

console = Console()


def ingest_pdf(pdf_path: str | Path, store: LanceStore | None = None) -> dict:
    pdf_path = Path(pdf_path)
    console.print(f"\n[bold blue]⬇ Ingesting:[/] {pdf_path.name}\n")

    if store is None:
        store = LanceStore(settings.lancedb_path)
        store.connect()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
    ) as progress:
        # 1. Parse PDF
        task = progress.add_task("Parsing PDF...", total=None)
        result = extract_text(pdf_path)
        progress.update(task, completed=True, description=f"Parsed {len(result.blocks)} blocks from {result.total_pages} pages")

        if not result.blocks:
            console.print("[yellow]⚠ No text blocks extracted from PDF.[/]")
            return {"status": "empty", "chunks": 0}

        # 2. Chunk
        task = progress.add_task("Chunking text...", total=None)
        block_dicts = [
            {"text": b.text, "page_num": b.page_num, "source_file": b.source_file}
            for b in result.blocks
        ]
        chunks = chunk_text_blocks(
            block_dicts,
            chunk_size=settings.chunk_size_tokens,
            overlap=settings.chunk_overlap_tokens,
        )
        progress.update(task, completed=True, description=f"Created {len(chunks)} chunks")

        if not chunks:
            console.print("[yellow]⚠ No chunks produced.[/]")
            return {"status": "empty", "chunks": 0}

        # 3. Embed
        task = progress.add_task("Generating embeddings...", total=None)
        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts, model_name=settings.embedding_model, show_progress=False)
        progress.update(task, completed=True, description=f"Embedded {len(chunks)} chunks ({embeddings.shape[1]}d)")

        # 4. Store
        task = progress.add_task("Storing in LanceDB...", total=None)
        store.create_chunks_table(
            chunk_ids=[c.chunk_id for c in chunks],
            texts=texts,
            embeddings=embeddings,
            source_files=[c.source_file for c in chunks],
            page_nums=[c.page_num for c in chunks],
        )
        total = store.get_chunk_count()
        progress.update(task, completed=True, description=f"Stored. Total chunks in DB: {total}")

    console.print(f"\n[bold green]✓ Done![/] {len(chunks)} chunks from [bold]{pdf_path.name}[/]\n")

    return {
        "status": "success",
        "source_file": pdf_path.name,
        "pages": result.total_pages,
        "blocks": len(result.blocks),
        "chunks": len(chunks),
        "embedding_dim": embeddings.shape[1],
        "total_chunks_in_db": total,
    }
