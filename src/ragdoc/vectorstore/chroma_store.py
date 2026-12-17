"""ChromaDB persistence layer.

PostgreSQL remains the source of truth for chunk text and metadata; ChromaDB
stores the vector index (id -> embedding + lightweight metadata) so document
updates/deletions stay a single id-based operation per store.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ragdoc.config import get_settings
from ragdoc.embeddings import EMBEDDING_DIM, get_embedder
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "rag_chunks"


@dataclass
class VectorHit:
    chunk_id: str
    distance: float
    metadata: dict

    @property
    def similarity(self) -> float:
        # cosine distance -> cosine similarity
        return 1.0 - self.distance


class ChromaVectorStore:
    def __init__(self, persist_dir: str | Path, dimension: int = EMBEDDING_DIM) -> None:
        import chromadb

        self.persist_dir = str(persist_dir)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "hnsw:M": 16},
            embedding_function=None,  # vectors are supplied by our own embedder
        )
        self.dimension = dimension
        logger.info("ChromaDB collection '%s' ready at %s", COLLECTION_NAME, self.persist_dir)

    # -- writes -----------------------------------------------------------
    def upsert(
        self,
        ids: list[str],
        embeddings: np.ndarray,
        metadatas: list[dict],
    ) -> None:
        if not ids:
            return
        assert len(ids) == len(metadatas) == embeddings.shape[0]
        self.collection.upsert(
            ids=ids,
            embeddings=[vec.tolist() for vec in embeddings],
            metadatas=metadatas,
        )

    def upsert_and_prune(
        self,
        ids: list[str],
        embeddings: np.ndarray,
        metadatas: list[dict],
        document_id: str,
    ) -> int:
        """Upsert current chunk vectors, then remove stale vectors of the same
        document (ids no longer present). Upserting before pruning means a
        failure mid-way never leaves a *missing* vector for a live chunk;
        read paths additionally skip orphan ids not present in PostgreSQL."""
        self.upsert(ids, embeddings, metadatas)
        existing = self.collection.get(
            where={"document_id": {"$eq": document_id}}, include=[]
        )["ids"]
        stale = [i for i in existing if i not in set(ids)]
        if stale:
            self.collection.delete(ids=stale)
        return len(stale)

    def delete_document(self, document_id: str, owner_id: str | None = None) -> int:
        where: dict = {"document_id": {"$eq": document_id}}
        if owner_id:
            where = {"$and": [where, {"owner_id": {"$eq": owner_id}}]}
        before = self.collection.get(where=where, include=[])["ids"]
        if before:
            self.collection.delete(ids=before)
        return len(before)

    def delete_ids(self, ids: list[str]) -> None:
        if ids:
            self.collection.delete(ids=ids)

    def reset(self) -> None:
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "hnsw:M": 16},
            embedding_function=None,
        )

    # -- reads ------------------------------------------------------------
    def query(
        self,
        embedding: np.ndarray,
        top_k: int = 40,
        owner_id: str | None = None,
        document_ids: list[str] | None = None,
        doc_types: list[str] | None = None,
    ) -> list[VectorHit]:
        conditions: list[dict] = []
        if owner_id:
            conditions.append({"owner_id": {"$eq": owner_id}})
        if document_ids:
            conditions.append({"document_id": {"$in": document_ids}})
        if doc_types:
            conditions.append({"doc_type": {"$in": doc_types}})
        where: dict | None = None
        if len(conditions) == 1:
            where = conditions[0]
        elif conditions:
            where = {"$and": conditions}

        count = self.collection.count()
        if count == 0:
            return []
        n = min(top_k, count)
        res = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=n,
            where=where,
            include=["metadatas", "distances"],
        )
        hits: list[VectorHit] = []
        ids = res.get("ids", [[]])[0]
        distances = res.get("distances", [[]])[0]
        metadatas = res.get("metadatas", [[]])[0]
        for chunk_id, distance, meta in zip(ids, distances, metadatas):
            hits.append(VectorHit(chunk_id=chunk_id, distance=float(distance), metadata=meta or {}))
        return hits

    def count(self) -> int:
        return self.collection.count()


@lru_cache(maxsize=1)
def get_vector_store() -> ChromaVectorStore:
    settings = get_settings()
    return ChromaVectorStore(settings.chroma_dir)


def reset_vector_store_cache() -> None:
    get_vector_store.cache_clear()
