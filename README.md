# Edgewise

**A controlled GraphRAG reasoning engine for cross-domain technical research.**

Standard Retrieval-Augmented Generation (RAG) is blind to structural connections. It cannot reliably bridge the vocabulary gap between theoretical concepts in academic PDFs and their concrete implementations in a codebase. 

Edgewise solves this by building a dual-indexed Knowledge Graph before it searches. It extracts typed relationships from unstructured text, explicitly maps multi-hop reasoning paths via Neo4j, and hydrates those paths with raw text from a local vector store to provide LLMs with structured, traceable context.

## Architecture

```mermaid
graph TB
    subgraph Ingestion ["⬇ Ingestion Pipeline"]
        PDF["📄 PDF Papers"]
        PARSE["PyMuPDF Parser"]
        CHUNK["Token Chunker<br/>(512 tokens, 50 overlap)"]
        EMBED["Sentence-Transformers<br/>(all-MiniLM-L6-v2)"]
        PDF --> PARSE --> CHUNK --> EMBED
    end

    subgraph Extraction ["🔍 KG Extraction"]
        GROQ["Groq API<br/>(Llama-3-70B)"]
        TRIPLES["Triple Extraction<br/>(subject, relation, object)"]
        RESOLVE["Entity Resolution<br/>(Context-Aware Merging)"]
        GROQ --> TRIPLES --> RESOLVE
    end

    subgraph Storage ["💾 Dual Index"]
        LANCE["LanceDB<br/>(Vector Store)"]
        NEO4J["Neo4j<br/>(Graph Store)"]
    end

    subgraph Retrieval ["🔎 Query Pipeline"]
        QUERY["Query Embedding"]
        TRAVERSE["Multi-Hop Traversal<br/>(2-3 hops)"]
        SCORE["Path Scoring<br/>(Geometric Mean)"]
        HYDRATE["Context Hydration"]
        SYNTH["LLM Synthesis<br/>+ Citations"]
        QUERY --> TRAVERSE --> SCORE --> HYDRATE --> SYNTH
    end

    EMBED --> LANCE
    CHUNK --> GROQ
    RESOLVE --> NEO4J
    LANCE --> QUERY
    NEO4J --> TRAVERSE
    LANCE --> HYDRATE

    subgraph API ["🌐 API & Frontend"]
        FAST["FastAPI"]
        CELERY["Celery + Redis"]
        NEXT["Next.js UI"]
    end

    SYNTH --> FAST
    FAST --> NEXT
    CELERY --> GROQ
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| PDF Parsing | PyMuPDF (fitz) | Text extraction from research papers |
| Chunking | tiktoken | Token-based text splitting |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Local, free 384-dim embeddings |
| Vector Store | LanceDB | In-process vector similarity search |
| Graph Store | Neo4j Community | Relationship storage + Cypher traversal |
| LLM Extraction | Groq API (Llama-3-70B) | Fast, free triple extraction |
| API | FastAPI + Celery + Redis | Async ingestion + REST endpoints |
| Frontend | Next.js | Citation UI + graph visualization |

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- [Groq API key](https://console.groq.com/keys) (free)

### Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/YOUR_USERNAME/EdgeWise.git
cd EdgeWise

# 2. Start infrastructure services
docker compose up -d

# 3. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS/Linux

# 4. Install in editable mode with dev dependencies
pip install -e ".[dev]"

# 5. Copy and configure environment
copy .env.example .env
# Edit .env and add your GROQ_API_KEY

# 6. Verify installation
python -m edgewise --version
pytest tests/
```

### Usage

```bash
# Ingest a PDF paper
python -m edgewise ingest path/to/paper.pdf

# Query the knowledge graph
python -m edgewise query "How does attention mechanism relate to gradient flow?"

# View graph statistics
python -m edgewise stats

# Start the API server
python -m edgewise serve --reload
```

## Project Structure

```
EdgeWise/
├── src/edgewise/              # Main package
│   ├── ingest/                # PDF → chunks → embeddings
│   ├── graph/                 # KG extraction + Neo4j
│   ├── retrieval/             # Query + traversal + synthesis
│   ├── api/                   # FastAPI endpoints
│   ├── storage/               # LanceDB wrapper
│   ├── cli.py                 # CLI dispatcher
│   └── config.py              # Pydantic Settings
├── tests/                     # Test suite
├── data/
│   ├── papers/                # Input PDFs
│   └── golden/                # Evaluation dataset
├── docker-compose.yml         # Neo4j + Redis
├── pyproject.toml             # Build config + dependencies
└── .env.example               # Environment template
```

## Technical Differentiators

1. **Context-Aware Entity Resolution** — Entities are embedded alongside surrounding context to prevent catastrophic false merges (e.g., merging `Apple (Fruit)` and `Apple (Company)`).
2. **Dynamic Supernode Pruning** — Cypher queries dynamically filter out top-percentile degree hubs to prevent graph explosions.
3. **Length-Normalized Confidence Scoring** — Path confidence uses geometric mean to prevent "short-path bias" during multi-hop retrieval.
4. **Graceful Fallback** — If no valid graph path meets confidence thresholds, the system falls back to pure vector semantic search.

## Roadmap

- [ ] **Phase 1:** Foundation & Data — PDF ingestion, chunking, embedding pipeline
- [ ] **Phase 2:** Knowledge Graph Construction — Triple extraction, entity resolution, Neo4j
- [ ] **Phase 3:** Retrieval & Reasoning — Multi-hop traversal, scoring, FastAPI
- [ ] **Phase 4:** Frontend & Polish — Next.js UI, evaluation, documentation

---

*Developed as a proof-of-concept for enterprise-grade automated reasoning.*
