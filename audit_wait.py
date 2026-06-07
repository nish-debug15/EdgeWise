import time, sys
from neo4j import GraphDatabase
for i in range(15):
    try:
        d = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j","edgewise_dev_2026"))
        d.verify_connectivity()
        print("CONNECTED")
        d.close()
        sys.exit(0)
    except Exception as e:
        print(f"attempt {i+1}: {e}")
        time.sleep(5)
print("FAILED")
sys.exit(1)
