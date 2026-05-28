"""FastAPI application — route definitions.

Endpoints (planned):
    POST /ingest           — Queue a PDF for ingestion
    POST /query            — Query the knowledge graph
    GET  /graph/stats      — Return graph statistics
    GET  /graph/subgraph/{node_id} — Return a node's neighborhood

TODO(Phase 3, Week 8): Implement FastAPI endpoints.
"""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(
    title="Edgewise API",
    description="GraphRAG reasoning engine for cross-domain technical research.",
    version="0.1.0",
)


@app.get("/health")
async def health_check() -> dict:
    """Basic health check endpoint."""
    return {"status": "ok", "version": "0.1.0"}
