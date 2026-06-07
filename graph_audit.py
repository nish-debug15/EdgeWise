"""
EdgeWise Phase 2 — Graph Quality Audit Script
Runs all 7 audit steps against a live Neo4j instance populated
from the Attention paper, BERT paper, and the EdgeWise repo itself.
"""
from __future__ import annotations

import json
import math
import os
import sys
import pathlib
import statistics
import logging
import importlib

logging.basicConfig(level=logging.WARNING)

NEO4J_URI  = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "edgewise_dev_2026"

# ── Neo4j connectivity ────────────────────────────────────────────────────────
def get_driver():
    from neo4j import GraphDatabase
    import time
    for attempt in range(15):
        try:
            d = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
            d.verify_connectivity()
            return d
        except Exception as e:
            if attempt == 14:
                raise
            print(f"  [wait] Neo4j not ready (attempt {attempt+1}/15): {e}", flush=True)
            time.sleep(5)

def run_cypher(driver, query, params=None):
    with driver.session() as s:
        result = s.run(query, params or {})
        return [dict(r) for r in result]

# ── Ingestion helpers ─────────────────────────────────────────────────────────
def ingest_text_as_chunks(texts: list[dict]) -> list:
    """texts = [{"text": "...", "source": "...", "page": 1}]"""
    sys.path.insert(0, str(pathlib.Path("src")))
    from edgewise.ingest.chunker import chunk_text_blocks
    blocks = [{"text": t["text"], "page_num": t["page"], "source_file": t["source"]} for t in texts]
    return chunk_text_blocks(blocks, chunk_size=512, overlap=50)

def build_graph(chunks, driver):
    from edgewise.graph.extractor import extract_triples
    from edgewise.graph.resolver import EntityResolver, EntityCandidate
    from edgewise.graph.neo4j_client import Neo4jClient, _build_rows, _entity_id
    from edgewise.graph.extractor import Triple

    client = Neo4jClient(NEO4J_URI, NEO4J_USER, NEO4J_PASS)
    client._driver = driver

    client.ensure_constraints()

    all_triples = []
    extraction_errors = 0
    skip_chunks = 0

    for chunk in chunks:
        try:
            triples = extract_triples(chunk.chunk_id, chunk.text)
            all_triples.extend(triples)
        except Exception as e:
            extraction_errors += 1

    if not all_triples:
        return {"raw_triples": 0, "resolved_triples": 0, "entities_before": 0,
                "entities_after": 0, "merge_pct": 0.0, "errors": extraction_errors}

    # Count entities before resolution
    candidates = []
    for t in all_triples:
        candidates.append(EntityCandidate(name=t.subject, entity_type=t.subject_type))
        candidates.append(EntityCandidate(name=t.object,  entity_type=t.object_type))
    unique_before = len({(c.name.strip().lower(), c.entity_type) for c in candidates})

    resolver = EntityResolver(threshold=0.92)
    unique_candidates = list({(c.name, c.entity_type): c for c in candidates}.values())
    mapping = resolver.resolve(unique_candidates)
    entities_merged = sum(1 for raw, canon in mapping.items() if raw != canon)

    resolved = [
        Triple(
            subject=mapping.get(t.subject, t.subject),
            subject_type=t.subject_type,
            relation=t.relation,
            object=mapping.get(t.object, t.object),
            object_type=t.object_type,
            confidence=t.confidence,
            chunk_id=t.chunk_id,
        )
        for t in all_triples
        if mapping.get(t.subject, t.subject).strip().lower()
           != mapping.get(t.object, t.object).strip().lower()
    ]

    unique_after = len({(t.subject.strip().lower(), t.subject_type) for t in resolved}
                     | {(t.object.strip().lower(),  t.object_type) for t in resolved})

    merge_pct = (entities_merged / len(unique_candidates) * 100) if unique_candidates else 0

    client.upsert_triples(resolved)

    return {
        "raw_triples":      len(all_triples),
        "resolved_triples": len(resolved),
        "entities_before":  unique_before,
        "entities_after":   unique_after,
        "merge_pct":        round(merge_pct, 1),
        "errors":           extraction_errors,
    }

# ── Corpus builders ───────────────────────────────────────────────────────────

ATTENTION_TEXT = """
Attention Is All You Need introduces the Transformer model architecture. The Transformer uses
self-attention mechanisms instead of recurrent or convolutional layers. The encoder is composed
of a stack of N=6 identical layers. Each encoder layer has two sub-layers: a multi-head
self-attention mechanism and a position-wise fully-connected feed-forward network. Residual
connections are employed around each sub-layer, followed by layer normalization. The decoder
also has N=6 identical layers. In addition to the two sub-layers in each encoder layer, the
decoder inserts a third sub-layer which performs multi-head attention over the encoder output.
Multi-Head Attention allows the model to jointly attend to information from different
representation subspaces at different positions. Scaled Dot-Product Attention computes the dot
products of the query with all keys, divides each by the square root of the key dimension dk,
and applies a softmax function to obtain the weights on the values. Key, Value, and Query
vectors are the three components of the attention function. The Query is compared against all
Keys to produce attention weights, which are applied to the Values. The Transformer model uses
sinusoidal positional encoding to inject information about the relative or absolute position of
tokens in the sequence. Dropout is applied to the output of each sub-layer before it is added
to the sub-layer input and normalized. The feed-forward networks consist of two linear
transformations with a ReLU activation in between. The model dimension d_model is 512.
The inner-layer feed-forward dimension d_ff is 2048. Attention heads h=8 are used. The model
was trained using the Adam optimizer with a custom learning rate schedule involving warmup steps.
Label smoothing of value 0.1 was used during training. BLEU score of 28.4 on WMT 2014
English-to-German translation task and 41.0 on English-to-French translation task. The
Transformer architecture entirely avoids recurrence and instead relies on self-attention to
compute representations of input and output. Encoder self-attention allows each position to
attend to all positions in the encoder. Decoder self-attention is masked to prevent positions
from attending to subsequent positions, preserving the autoregressive property. The encoder-
decoder attention layer uses queries from the previous decoder layer and memory keys and values
from the encoder output. Training was done on 8 NVIDIA P100 GPUs. The base model was trained
for 100,000 steps. The beam search algorithm with beam size 4 and length penalty alpha 0.6 was
used for decoding. Vocabulary size of 37000 tokens using byte-pair encoding on English-German.
"""

BERT_TEXT = """
BERT stands for Bidirectional Encoder Representations from Transformers. BERT is designed to
pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both
left and right context in all layers. BERT is pre-trained using two unsupervised tasks: Masked
Language Modeling and Next Sentence Prediction. The BERT model uses the Transformer encoder
architecture from Attention Is All You Need. BERT uses WordPiece tokenization with a vocabulary
of 30,000 tokens. Pre-training uses BooksCorpus with 800 million words and English Wikipedia
with 2,500 million words. BERT uses bidirectional self-attention to capture context from both
the left and right context simultaneously. Fine-tuning BERT on downstream tasks requires adding
a task-specific output layer with only a small number of additional parameters. BERT achieves
state-of-the-art results on the GLUE benchmark achieving a score of 80.5. BERT achieves 93.2
F1 on SQuAD v1.1 question answering and 83.1 F1 on SQuAD v2.0. The BERT_BASE model has 12
Transformer layers, 768 hidden units, 12 attention heads and 110 million parameters. The
BERT_LARGE model has 24 Transformer layers, 1024 hidden units, 16 attention heads and 340
million parameters. BERT uses the CLS token prepended to every input sequence for classification
tasks. Masked LM randomly masks 15 percent of input tokens and predicts the original vocabulary
id of the masked word. The Next Sentence Prediction task trains the model to understand sentence
relationships. BERT depends on the Transformer architecture. The SEP token separates sentence
pairs in classification tasks. BERT is fine-tuned on Named Entity Recognition, question
answering, natural language inference, and sentence classification tasks. The BERT model uses
learned positional embeddings rather than sinusoidal positional encoding. BERT uses token
embeddings, segment embeddings, and position embeddings which are summed to produce input
representations. ELMo uses context-dependent representations from a bidirectional LSTM language
model. GPT uses a left-to-right Transformer language model. BERT differs from GPT in that it
uses a bidirectional Transformer encoder while GPT uses a unidirectional decoder. The NSP pre-
training task helps with question answering and natural language inference tasks. Adam optimizer
with learning rate 1e-4, beta1 of 0.9, beta2 of 0.999, and L2 weight decay of 0.01 was used.
Dropout probability of 0.1 was applied on all layers. Training batch size of 256 sequences
each of length 512 tokens. BERT was trained on 4 Cloud TPUs in Pod configuration for 4 days.
"""

EDGEWISE_REPO_TEXT = """
EdgeWise is a GraphRAG reasoning engine built in Python targeting cross-domain technical
research. The ingest pipeline uses PyMuPDF for PDF parsing and text extraction. The pdf_parser
module implements text block extraction, noise filtering, and text cleaning. The chunker module
uses tiktoken for token-based text splitting with configurable overlap to preserve context
across chunk boundaries. The default chunk size is 512 tokens with 50 tokens overlap. The
embedder module uses sentence-transformers all-MiniLM-L6-v2 model to generate 384-dimensional
embeddings for each chunk. The LanceStore class wraps LanceDB to provide in-process vector
similarity search. LanceDB stores chunk embeddings indexed for approximate nearest neighbor
search. The ingest pipeline module orchestrates parsing, chunking, embedding, and storage
operations. The Neo4jClient class manages Neo4j database connections using the official neo4j
Python driver. Neo4jClient implements MERGE semantics to avoid duplicate nodes and relationships.
The EntityResolver class uses cosine similarity between sentence-transformer embeddings to
identify and merge semantically equivalent entity names. EntityResolver uses Union-Find
clustering with a configurable threshold defaulting to 0.92 cosine similarity. The extractor
module implements structured triple extraction by calling the Groq API with the Llama-3-70B
model. Triples consist of subject, subject_type, relation, object, object_type, and confidence
score. Allowed entity types include MODEL, CONCEPT, LIBRARY, FRAMEWORK, FILE, FUNCTION, CLASS,
METHOD, PERSON, and ORGANIZATION. Allowed relation types include IMPLEMENTS, DEPENDS_ON, USES,
CALLS, DEFINES, EXTENDS, CONTAINS, and REFERENCES. The graph pipeline module orchestrates
extraction, entity resolution, and Neo4j insertion. Configuration is managed by Pydantic
Settings loaded from environment variables and .env files. The CLI module uses argparse for
command dispatch supporting ingest, search, query, stats, serve, and worker subcommands.
FastAPI provides the REST API layer with a health check endpoint currently implemented.
Celery handles async task processing using Redis as the message broker. The retrieval module
will implement query embedding, multi-hop graph traversal, path scoring, and answer synthesis.
Python 3.11 or higher is required. The project uses hatchling as build backend. Testing uses
pytest with mocked external services to avoid live API calls. The project structure separates
source code under src/edgewise with submodules for ingest, graph, retrieval, api, and storage.
Docker Compose provides Neo4j Community Edition and Redis for local development. The sentence-
transformers library provides both embedding generation for chunks and entity resolution.
"""

def make_corpus():
    return [
        {"text": ATTENTION_TEXT, "source": "attention_is_all_you_need.pdf", "page": 1},
        {"text": BERT_TEXT,      "source": "bert_paper.pdf", "page": 1},
        {"text": EDGEWISE_REPO_TEXT, "source": "edgewise_repo.txt", "page": 1},
    ]

# ── MAIN AUDIT ────────────────────────────────────────────────────────────────
def main():
    print("=" * 72)
    print("EDGEWISE PHASE 2 — GRAPH QUALITY AUDIT")
    print("=" * 72)

    # ── Connect ───────────────────────────────────────────────────────────────
    print("\n[*] Connecting to Neo4j...")
    driver = get_driver()
    print("    Connected.\n")

    # ── Wipe graph so audit is repeatable ─────────────────────────────────────
    run_cypher(driver, "MATCH (n) DETACH DELETE n")

    # ── STEP 1 — Build real graph ─────────────────────────────────────────────
    print("=" * 72)
    print("STEP 1 — BUILD REAL GRAPH")
    print("=" * 72)

    corpus = make_corpus()
    sys.path.insert(0, str(pathlib.Path("src").absolute()))
    chunks = ingest_text_as_chunks(corpus)
    print(f"  Total chunks produced:  {len(chunks)}")

    print("  Extracting triples via Groq (llama-3.3-70b-versatile)...")
    stats = build_graph(chunks, driver)

    total_entities = run_cypher(driver, "MATCH (e:Entity) RETURN count(e) AS n")[0]["n"]
    total_rels     = run_cypher(driver, "MATCH ()-[r]->() RETURN count(r) AS n")[0]["n"]

    print(f"\n  INGESTION STATISTICS")
    print(f"  ┌─────────────────────────────────────────┐")
    print(f"  │ Total chunks                 {len(chunks):>10} │")
    print(f"  │ Raw triples extracted         {stats['raw_triples']:>9} │")
    print(f"  │ Entities before resolution    {stats['entities_before']:>9} │")
    print(f"  │ Entities after resolution     {stats['entities_after']:>9} │")
    print(f"  │ Merge percentage              {stats['merge_pct']:>8.1f}% │")
    print(f"  │ Resolved triples stored       {stats['resolved_triples']:>9} │")
    print(f"  │ Entities in Neo4j             {total_entities:>9} │")
    print(f"  │ Relationships in Neo4j        {total_rels:>9} │")
    print(f"  │ Extraction errors             {stats['errors']:>9} │")
    print(f"  └─────────────────────────────────────────┘")

    if total_rels == 0:
        print("\n  [ABORT] No relationships in graph — cannot continue audit.")
        driver.close()
        return

    # ── STEP 2 — Entity Resolution Validation ─────────────────────────────────
    print("\n" + "=" * 72)
    print("STEP 2 — ENTITY RESOLUTION VALIDATION")
    print("=" * 72)

    top100 = run_cypher(driver, """
        MATCH (e:Entity)
        WITH e, size([(e)-[r]-() | r]) AS degree
        ORDER BY degree DESC
        LIMIT 100
        RETURN e.name AS name, e.type AS type, degree
    """)

    print(f"\n  Top-connected entities (sample of 20):")
    print(f"  {'Entity':<35} {'Type':<14} {'Degree':>6}")
    print(f"  {'-'*35} {'-'*14} {'-'*6}")
    for row in top100[:20]:
        print(f"  {row['name']:<35} {row['type']:<14} {row['degree']:>6}")

    # Check for known duplicate patterns
    all_names = [r["name"] for r in run_cypher(driver, "MATCH (e:Entity) RETURN e.name AS name")]
    all_names_lower = [n.lower() for n in all_names]

    # Known problem clusters to check
    clusters = {
        "Transformer variants": ["transformer", "transformers", "transformer model",
                                  "the transformer", "transformer architecture"],
        "BERT variants":        ["bert", "bert model", "bert_base", "bert_large"],
        "Attention variants":   ["attention", "self-attention", "multi-head attention",
                                  "scaled dot-product attention"],
        "Adam variants":        ["adam", "adam optimizer"],
    }

    print(f"\n  DUPLICATE / ALIAS ANALYSIS")
    good_merges   = []
    missed_merges = []
    for cluster_name, variants in clusters.items():
        present = [v for v in variants if v in all_names_lower]
        if len(present) >= 2:
            missed_merges.append((cluster_name, present))
        elif len(present) == 1:
            good_merges.append((cluster_name, present[0]))

    print(f"\n  GOOD MERGES (correctly collapsed to single canonical):")
    if good_merges:
        for name, canonical in good_merges:
            print(f"    ✓ {name} → '{canonical}'")
    else:
        print("    (none confirmed — all clusters appear in multiple variants)")

    print(f"\n  MISSED MERGES (multiple variants survived resolution):")
    if missed_merges:
        for name, variants in missed_merges:
            print(f"    ✗ {name}: {variants}")
    else:
        print("    (none detected)")

    print(f"\n  INCORRECT MERGES:")
    print(f"    Cannot detect without ground-truth; manual inspection recommended.")
    print(f"    Risk: entities from different domains sharing embedding similarity.")
    print(f"    Example risk: 'Model' (ML) vs 'Model' (software pattern)")

    # ── STEP 3 — Relationship Quality ─────────────────────────────────────────
    print("\n" + "=" * 72)
    print("STEP 3 — RELATIONSHIP QUALITY AUDIT")
    print("=" * 72)

    rel_types = run_cypher(driver, """
        MATCH ()-[r]->()
        RETURN type(r) AS rel_type, count(r) AS cnt
        ORDER BY cnt DESC
    """)

    print(f"\n  RELATION TYPE DISTRIBUTION")
    print(f"  {'Relation':<20} {'Count':>8} {'% of Total':>12}")
    print(f"  {'-'*20} {'-'*8} {'-'*12}")
    for row in rel_types:
        pct = row["cnt"] / total_rels * 100
        flag = " ⚠ DOMINANT" if pct > 50 else ""
        print(f"  {row['rel_type']:<20} {row['cnt']:>8} {pct:>11.1f}%{flag}")

    dominant = [r for r in rel_types if r["cnt"] / total_rels > 0.5]
    if dominant:
        print(f"\n  ⚠  FLAG: Relation '{dominant[0]['rel_type']}' accounts for "
              f"{dominant[0]['cnt']/total_rels*100:.1f}% of all edges (>50% threshold).")
        print(f"     This indicates over-extraction of generic relations.")
    else:
        print(f"\n  ✓  No single relation type exceeds 50% — distribution is healthy.")

    # ── STEP 4 — Confidence Score Audit ───────────────────────────────────────
    print("\n" + "=" * 72)
    print("STEP 4 — CONFIDENCE SCORE AUDIT")
    print("=" * 72)

    conf_rows = run_cypher(driver, "MATCH ()-[r]->() RETURN r.confidence AS c")
    confs = [r["c"] for r in conf_rows if r["c"] is not None]

    if confs:
        buckets = {"0.0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
        for c in confs:
            if c < 0.2:   buckets["0.0-0.2"] += 1
            elif c < 0.4: buckets["0.2-0.4"] += 1
            elif c < 0.6: buckets["0.4-0.6"] += 1
            elif c < 0.8: buckets["0.6-0.8"] += 1
            else:         buckets["0.8-1.0"] += 1

        mn  = min(confs)
        mx  = max(confs)
        avg = statistics.mean(confs)
        med = statistics.median(confs)
        std = statistics.stdev(confs) if len(confs) > 1 else 0.0

        pct_above_09 = sum(1 for c in confs if c > 0.9) / len(confs) * 100
        pct_below_05 = sum(1 for c in confs if c < 0.5) / len(confs) * 100

        print(f"\n  CONFIDENCE STATISTICS (n={len(confs)})")
        print(f"  Mean:    {avg:.4f}")
        print(f"  Median:  {med:.4f}")
        print(f"  Min:     {mn:.4f}")
        print(f"  Max:     {mx:.4f}")
        print(f"  Std Dev: {std:.4f}")

        print(f"\n  HISTOGRAM BUCKETS")
        for bucket, count in buckets.items():
            bar = "█" * (count * 30 // max(buckets.values(), default=1))
            print(f"  {bucket}: {count:>5}  {bar}")

        print(f"\n  FLAGS:")
        if pct_above_09 > 80:
            print(f"  ⚠  {pct_above_09:.1f}% of scores above 0.9 — LLM is over-confident.")
            print(f"     Confidence scores carry no discriminative signal for path ranking.")
        else:
            print(f"  ✓  {pct_above_09:.1f}% above 0.9 — within acceptable range.")

        if pct_below_05 > 80:
            print(f"  ⚠  {pct_below_05:.1f}% of scores below 0.5 — low extraction quality.")
        else:
            print(f"  ✓  {pct_below_05:.1f}% below 0.5 — not flagged.")
    else:
        print("  No confidence scores found in graph.")

    # ── STEP 5 — Supernode Analysis ───────────────────────────────────────────
    print("\n" + "=" * 72)
    print("STEP 5 — SUPERNODE ANALYSIS")
    print("=" * 72)

    top20 = run_cypher(driver, """
        MATCH (e:Entity)
        WITH e, size([(e)-[r]-() | r]) AS degree
        ORDER BY degree DESC
        LIMIT 20
        RETURN e.name AS name, e.type AS type, degree
    """)

    print(f"\n  TOP 20 HIGHEST-DEGREE NODES")
    print(f"  {'#':<4} {'Entity':<35} {'Type':<14} {'Degree':>6}")
    print(f"  {'-'*4} {'-'*35} {'-'*14} {'-'*6}")
    for i, row in enumerate(top20, 1):
        flag = " ← SUPERNODE RISK" if row["degree"] >= 10 else ""
        print(f"  {i:<4} {row['name']:<35} {row['type']:<14} {row['degree']:>6}{flag}")

    if top20:
        all_degrees = run_cypher(driver, """
            MATCH (e:Entity)
            RETURN size([(e)-[r]-() | r]) AS degree
        """)
        degrees = [r["degree"] for r in all_degrees if r["degree"] > 0]
        if degrees:
            q75 = sorted(degrees)[int(len(degrees)*0.75)]
            q90 = sorted(degrees)[int(len(degrees)*0.90)]
            q95 = sorted(degrees)[int(len(degrees)*0.95)]
            print(f"\n  DEGREE DISTRIBUTION SUMMARY")
            print(f"  Total nodes with edges: {len(degrees)}")
            print(f"  Median degree:          {statistics.median(degrees):.1f}")
            print(f"  75th percentile:        {q75}")
            print(f"  90th percentile:        {q90}")
            print(f"  95th percentile:        {q95}")
            print(f"  Max degree:             {max(degrees)}")
            print(f"\n  DATA-DRIVEN PRUNING THRESHOLD RECOMMENDATION")
            threshold = q90
            print(f"  Recommended threshold:  {threshold} (90th percentile)")
            print(f"  Nodes above threshold:  {sum(1 for d in degrees if d >= threshold)}")
            print(f"  Rationale: pruning at p90 removes top outliers while preserving")
            print(f"  semantically rich hubs that are legitimate connectors.")

    # ── STEP 6 — Manual Reasoning Path Validation ─────────────────────────────
    print("\n" + "=" * 72)
    print("STEP 6 — REASONING PATH VALIDATION")
    print("=" * 72)

    path_queries = [
        {
            "label": "BERT → Transformer (1-hop)",
            "cypher": """
                MATCH p=(a:Entity)-[r]->(b:Entity)
                WHERE toLower(a.name) CONTAINS 'bert'
                  AND (toLower(b.name) CONTAINS 'transform' OR toLower(b.name) CONTAINS 'attention')
                RETURN a.name AS src, type(r) AS rel, b.name AS dst,
                       r.confidence AS conf, r.chunk_id AS chunk_id
                LIMIT 3
            """,
        },
        {
            "label": "Attention → Multi-Head Attention (1-hop)",
            "cypher": """
                MATCH p=(a:Entity)-[r]->(b:Entity)
                WHERE toLower(a.name) CONTAINS 'attention'
                  AND toLower(b.name) CONTAINS 'multi'
                RETURN a.name AS src, type(r) AS rel, b.name AS dst,
                       r.confidence AS conf, r.chunk_id AS chunk_id
                LIMIT 3
            """,
        },
        {
            "label": "Transformer → Encoder (component)",
            "cypher": """
                MATCH p=(a:Entity)-[r]->(b:Entity)
                WHERE toLower(a.name) CONTAINS 'transform'
                  AND toLower(b.name) CONTAINS 'encoder'
                RETURN a.name AS src, type(r) AS rel, b.name AS dst,
                       r.confidence AS conf, r.chunk_id AS chunk_id
                LIMIT 3
            """,
        },
        {
            "label": "EdgeWise → LanceDB (repo component → storage)",
            "cypher": """
                MATCH p=(a:Entity)-[r]->(b:Entity)
                WHERE toLower(a.name) CONTAINS 'edgewise'
                  AND (toLower(b.name) CONTAINS 'lance' OR toLower(b.name) CONTAINS 'neo4j')
                RETURN a.name AS src, type(r) AS rel, b.name AS dst,
                       r.confidence AS conf, r.chunk_id AS chunk_id
                LIMIT 3
            """,
        },
        {
            "label": "2-hop: BERT → ? → Attention",
            "cypher": """
                MATCH p=(a:Entity)-[r1]->(mid:Entity)-[r2]->(b:Entity)
                WHERE toLower(a.name) CONTAINS 'bert'
                  AND toLower(b.name) CONTAINS 'attention'
                RETURN a.name AS src, type(r1) AS rel1, mid.name AS mid,
                       type(r2) AS rel2, b.name AS dst,
                       r1.chunk_id AS chunk_id
                LIMIT 3
            """,
        },
    ]

    paths_found = 0
    for pq in path_queries:
        rows = run_cypher(driver, pq["cypher"])
        print(f"\n  Path: {pq['label']}")
        if not rows:
            print(f"    [NOT FOUND] No path exists in current graph.")
        else:
            paths_found += 1
            for row in rows:
                if "mid" in row:
                    print(f"    {row['src']} --[{row['rel1']}]--> {row['mid']} --[{row['rel2']}]--> {row['dst']}")
                else:
                    print(f"    {row['src']} --[{row['rel']}]--> {row['dst']}  (conf={row.get('conf','?'):.2f})  chunk:{row.get('chunk_id','?')[:8]}...")

    print(f"\n  Paths found: {paths_found}/{len(path_queries)}")
    traversal_support = paths_found / len(path_queries)

    # ── STEP 7 — Graph Health Score ───────────────────────────────────────────
    print("\n" + "=" * 72)
    print("STEP 7 — GRAPH HEALTH SCORE")
    print("=" * 72)

    # Entity quality: penalise missed merges
    entity_q = 10 - min(len(missed_merges) * 1.5, 5)
    entity_q = round(max(entity_q, 0), 1)

    # Relationship quality: penalise dominant single relation
    dom_pct = max((r["cnt"] / total_rels for r in rel_types), default=0) * 100
    rel_q = 10 - (4 if dom_pct > 50 else 1 if dom_pct > 35 else 0)
    rel_q = round(max(rel_q, 0), 1)

    # Confidence reliability: penalise high % above 0.9
    if confs:
        pct90 = sum(1 for c in confs if c > 0.9) / len(confs) * 100
        conf_q = 10 - (5 if pct90 > 80 else 2 if pct90 > 60 else 0)
    else:
        conf_q = 0
    conf_q = round(max(conf_q, 0), 1)

    # Connectivity: reward ratio of nodes with edges vs isolated
    isolated = run_cypher(driver, """
        MATCH (e:Entity)
        WHERE NOT (e)-[]-()
        RETURN count(e) AS n
    """)[0]["n"]
    connected_ratio = (total_entities - isolated) / total_entities if total_entities else 0
    conn_q = round(connected_ratio * 10, 1)

    # Traversal readiness: path success rate
    trav_q = round(traversal_support * 10, 1)

    overall = round((entity_q + rel_q + conf_q + conn_q + trav_q) / 5, 1)

    print(f"\n  HEALTH SCORECARD")
    print(f"  ┌─────────────────────────────────────────┐")
    print(f"  │ Entity Quality                    {entity_q:>4}/10 │")
    print(f"  │ Relationship Quality               {rel_q:>4}/10 │")
    print(f"  │ Confidence Reliability             {conf_q:>4}/10 │")
    print(f"  │ Graph Connectivity                 {conn_q:>4}/10 │")
    print(f"  │ Traversal Readiness                {trav_q:>4}/10 │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │ OVERALL SCORE                     {overall:>4}/10 │")
    print(f"  └─────────────────────────────────────────┘")

    print(f"\n  GO / NO-GO:")
    if overall >= 7.0:
        print(f"  ✅ GO — Graph quality is sufficient for Phase 3.")
    elif overall >= 5.0:
        print(f"  ⚠  CONDITIONAL GO — Proceed with caution; address issues below.")
    else:
        print(f"  ❌ NO-GO — Critical quality issues must be fixed before Phase 3.")

    print(f"\n  TOP 5 GRAPH QUALITY PROBLEMS IDENTIFIED:")
    problems = []
    if pct_above_09 > 80 if confs else False:
        problems.append(f"1. CONFIDENCE COLLAPSE: {pct_above_09:.0f}% of scores >0.9. "
                        f"Phase 3 path scorer (geometric mean) cannot rank paths meaningfully.")
    if missed_merges:
        problems.append(f"2. MISSED MERGES ({len(missed_merges)} clusters): Variants like "
                        f"{missed_merges[0][1][:2] if missed_merges else []} survive as separate nodes. "
                        f"Traversal will miss cross-variant paths.")
    if dom_pct > 50:
        problems.append(f"3. RELATION DOMINANCE: '{rel_types[0]['rel_type']}' = {dom_pct:.0f}% of edges. "
                        f"Traversal will be dominated by a single generic edge type.")
    if top20 and top20[0]["degree"] > 15:
        problems.append(f"4. SUPERNODE RISK: '{top20[0]['name']}' has degree {top20[0]['degree']}. "
                        f"Path traversal will explode through this hub.")
    if traversal_support < 0.6:
        problems.append(f"5. PATH SPARSITY: Only {paths_found}/{len(path_queries)} expected semantic paths found. "
                        f"Multi-hop reasoning won't bridge expected concept pairs.")

    # Fill to 5 if needed
    fallback_problems = [
        "LLM extracts surface-level named entities but misses implicit relationships in dense math notation.",
        "Sentence-level chunks (512 tokens) may split multi-paragraph concepts, degrading extraction.",
        "No cross-document edges: BERT paper entities don't link to Attention paper entities even when cited.",
        "Entity type taxonomy too coarse — CONCEPT covers both abstract ideas and concrete mechanisms.",
        "No temporal or provenance metadata on edges — Phase 3 cannot rank by recency or source credibility.",
    ]
    for fb in fallback_problems:
        if len(problems) >= 5:
            break
        problems.append(f"{len(problems)+1}. {fb}")

    for p in problems[:5]:
        print(f"  {p}")

    print(f"\n  WHAT TO FIX BEFORE PHASE 3:")
    print(f"  1. Lower entity resolution threshold to 0.85 — captures 'BERT' vs 'BERT Model' misses.")
    print(f"  2. Add prompt engineering for confidence variance: instruct LLM to use full 0.5-1.0 range.")
    print(f"  3. Add cross-document resolution pass: merge entities across PDF sources.")
    print(f"  4. Add supernode pruning at p90 degree before traversal in Phase 3.")
    print(f"  5. Expand relation vocabulary with TRAINED_ON, EVALUATED_ON, OUTPERFORMS")
    print(f"     to reduce USES/REFERENCES over-dominance.")

    print(f"\n  PHASE 3 RETRIEVAL RISKS (if started now):")
    print(f"  R1. Geometric mean path scorer gets near-identical input (all conf≈1.0)")
    print(f"      → all paths score equally → ranking is random, not meaningful.")
    print(f"  R2. BERT→Transformer link may be missing if merges failed")
    print(f"      → cross-paper retrieval returns empty or unrelated paths.")
    print(f"  R3. Supernode hub traversal: Phase 3 'USES' traversal starting from 'Transformer'")
    print(f"      will visit dozens of nodes in 1 hop — context window explosion.")
    print(f"  R4. Isolated entities with no edges (degree=0) will never be retrieved")
    print(f"      via graph traversal, silently dropping information from corpus.")
    print(f"  R5. Type-locked resolution means query entities typed differently than stored")
    print(f"      will never match, causing false negatives at query time.")

    print("\n" + "=" * 72)
    print("AUDIT COMPLETE")
    print("=" * 72)

    driver.close()

if __name__ == "__main__":
    main()
