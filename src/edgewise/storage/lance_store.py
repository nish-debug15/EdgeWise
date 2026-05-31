from __future__ import annotations

from pathlib import Path
from typing import Any

import lancedb
import numpy as np
import pyarrow as pa


class LanceStore:
    def __init__(self, db_path: str | Path = "./data/lancedb"):
        self._db_path = str(db_path)
        self._db: lancedb.DBConnection | None = None

    def connect(self) -> None:
        Path(self._db_path).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(self._db_path)

    @property
    def db(self) -> lancedb.DBConnection:
        if self._db is None:
            self.connect()
        return self._db

    def table_exists(self, name: str) -> bool:
        return name in self.db.list_tables().tables

    def create_chunks_table(
        self,
        chunk_ids: list[str],
        texts: list[str],
        embeddings: np.ndarray,
        source_files: list[str],
        page_nums: list[int],
    ) -> None:
        data = []
        for i in range(len(chunk_ids)):
            data.append({
                "chunk_id": chunk_ids[i],
                "text": texts[i],
                "vector": embeddings[i].tolist(),
                "source_file": source_files[i],
                "page_num": page_nums[i],
            })

        if self.table_exists("chunks"):
            table = self.db.open_table("chunks")
            table.add(data)
        else:
            self.db.create_table("chunks", data=data)

    def search_chunks(
        self,
        query_embedding: np.ndarray | list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not self.table_exists("chunks"):
            return []

        table = self.db.open_table("chunks")
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()

        results = (
            table.search(query_embedding)
            .limit(top_k)
            .to_list()
        )

        return [
            {
                "chunk_id": r["chunk_id"],
                "text": r["text"],
                "source_file": r["source_file"],
                "page_num": r["page_num"],
                "score": 1 - r.get("_distance", 0),
            }
            for r in results
        ]

    def get_chunk_count(self) -> int:
        if not self.table_exists("chunks"):
            return 0
        table = self.db.open_table("chunks")
        return table.count_rows()

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        if not self.table_exists("chunks"):
            return []

        table = self.db.open_table("chunks")
        id_filter = ", ".join(f"'{cid}'" for cid in chunk_ids)
        results = table.search().where(f"chunk_id IN ({id_filter})").to_list()

        return [
            {
                "chunk_id": r["chunk_id"],
                "text": r["text"],
                "source_file": r["source_file"],
                "page_num": r["page_num"],
            }
            for r in results
        ]
