"""
Day 1 verification — small re-ingest to confirm:
1. Entity nodes are distinct (not all collapsed to one due to old Cypher bug)
2. Graph is not corrupt
3. Relationship insertion works end-to-end
"""
from __future__ import annotations
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path("src").absolute()))

from neo4j import GraphDatabase
from edgewise.graph.extractor import extract_triples
from edgewise.graph.neo4j_client import Neo4jClient, _entity_id
from edgewise.graph.resolver import EntityResolver, EntityCandidate
from edgewise.graph.extractor import Triple
from edgewise.ingest.chunker import chunk_text_blocks

NEO4J_URI  = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "edgewise_dev_2026"

# Small, dense paragraph — should produce at least 8-10 distinct entities
SAMPLE = (
    "The Transformer model uses Multi-Head Attention. "
    "Multi-Head Attention depends on Scaled Dot-Product Attention. "
    "The encoder uses a feed-forward network. "
    "BERT depends on the Transformer architecture. "
    "BERT uses the Adam optimizer for training. "
    "PyTorch implements the Transformer model. "
    "sentence-transformers uses PyTorch as its backend framework."
)

def main() -> None:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    driver.verify_connectivity()
    print("[*] Connected to Neo4j")

    # Wipe
    with driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
    print("[*] Graph wiped")

    # Build one chunk manually
    blocks = [{"text": SAMPLE, "page_num": 1, "source_file": "verify.txt"}]
    chunks = chunk_text_blocks(blocks, chunk_size=512, overlap=0)
    print(f"[*] Chunks: {len(chunks)}")

    chunk = chunks[0]
    triples = extract_triples(chunk.chunk_id, chunk.text)
    print(f"[*] Raw triples extracted: {len(triples)}")

    if not triples:
        print("[!] No triples — check API key or extraction.")
        driver.close()
        return

    # Simple identity resolver (no merges — we want to see raw entities)
    client = Neo4jClient(NEO4J_URI, NEO4J_USER, NEO4J_PASS)
    client._driver = driver
    client.ensure_constraints()
    client.upsert_triples(triples)

    # Verify
    with driver.session() as s:
        entity_count = s.run("MATCH (e:Entity) RETURN count(e) AS n").single()["n"]
        rel_count    = s.run("MATCH ()-[r]->() RETURN count(r) AS n").single()["n"]
        entities     = [r["name"] for r in s.run("MATCH (e:Entity) RETURN e.name AS name ORDER BY name")]
        ids          = [r["id"]   for r in s.run("MATCH (e:Entity) RETURN e.id AS id ORDER BY id")]

    print(f"\n  Entities in graph:      {entity_count}")
    print(f"  Relationships in graph: {rel_count}")

    # Sanity check — if old bug present, all entities map to same node
    unique_ids = len(set(ids))
    print(f"  Unique entity IDs:      {unique_ids}")

    if entity_count <= 1 and len(triples) > 3:
        print("\n  [FAIL] Graph corruption detected — all entities collapsed to one node.")
        print("         Cypher bug NOT fixed.")
    elif entity_count != unique_ids:
        print(f"\n  [FAIL] ID collision: {entity_count} nodes but {unique_ids} unique IDs.")
    else:
        print(f"\n  [PASS] Graph integrity OK — {entity_count} distinct entities, {rel_count} edges.")

    print(f"\n  Entity names:")
    for name in sorted(entities):
        print(f"    - {name}")

    driver.close()

if __name__ == "__main__":
    main()
