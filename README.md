# Edgewise

**A controlled GraphRAG reasoning engine for cross-domain technical research.**

Standard Retrieval-Augmented Generation (RAG) is blind to structural connections. It cannot reliably bridge the vocabulary gap between theoretical concepts in academic PDFs and their concrete implementations in a codebase. 

Edgewise solves this by building a dual-indexed Knowledge Graph before it searches. It extracts typed relationships from unstructured text, explicitly maps multi-hop reasoning paths via Neo4j, and hydrates those paths with raw text from a local vector store to provide LLMs with structured, traceable context.

## Core Architecture 

This system relies on a lightweight, zero-cost local stack, separating asynchronous extraction from real-time traversal.

* **API & Orchestration:** FastAPI + Celery + Redis
* **Graph Store (Relationships):** Neo4j (AuraDB / Community Edition)
* **Vector Store (Semantics):** LanceDB (In-memory)
* **Extraction Engine:** Groq API (Llama-3-70B via strict JSON schema)
* **Frontend:** Next.js (Traceable Citation UI)

## Technical Differentiators

Unlike naive GraphRAG implementations, Edgewise implements strict traversal and data-quality constraints:

1. **Context-Aware Entity Resolution:** Bare strings are not embedded. Entities are embedded alongside their surrounding context to prevent catastrophic false merges (e.g., merging `Apple (Fruit)` and `Apple (Company)`).
2. **Dynamic Supernode Pruning:** Cypher queries dynamically filter out top-percentile degree hubs to prevent graph explosions and ensure the traversal follows highly specific, meaningful edges.
3. **Length-Normalized Confidence Scoring:** Edge confidence is scored via structural evidence, and path confidence is calculated using the geometric mean to prevent "short-path bias" during multi-hop retrieval.
4. **Graceful Fallback:** If a valid graph path is not found within confidence thresholds, the system defaults to pure vector semantic search without hallucinating a reasoning trace.

## Roadmap

- [ ] **Phase 1:** Asynchronous ingestion pipeline & semantic chunking.
- [ ] **Phase 2:** LLM-driven structured triple extraction (`subject, relation, object, chunk_id`).
- [ ] **Phase 3:** Context-aware entity resolution and Neo4j edge construction.
- [ ] **Phase 4:** Multi-hop Cypher traversal engine with Supernode pruning.
- [ ] **Phase 5:** Traceable Reasoning UI.

---
*Developed as a proof-of-concept for enterprise-grade automated reasoning.*
