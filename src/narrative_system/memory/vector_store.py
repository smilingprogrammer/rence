"""Vector memory utilities for semantic retrieval."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np
from chromadb import PersistentClient
from chromadb.utils import embedding_functions
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from narrative_system.config import get_settings


@dataclass
class VectorDocument:
    doc_id: str
    text: str
    metadata: Optional[dict] = None
    embedding: Optional[Sequence[float]] = None


class VectorMemory:
    """Abstraction over Qdrant + Chroma for hybrid workflows."""

    def __init__(self, collection: str = "narrative_context") -> None:
        settings = get_settings()
        self.collection = collection
        self.qdrant = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        self.chroma = PersistentClient(path=settings.chroma_persist_dir)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")
        self._ensure_collections()

    def _ensure_collections(self) -> None:
        if self.collection not in {c.name for c in self.chroma.list_collections()}:
            self.chroma.create_collection(name=self.collection, metadata={"hnsw:space": "cosine"})
        try:
            self.qdrant.get_collection(self.collection)
        except Exception:
            self.qdrant.recreate_collection(
                collection_name=self.collection,
                vectors_config=qdrant_models.VectorParams(size=384, distance=qdrant_models.Distance.COSINE),
            )

    def upsert(self, documents: Iterable[VectorDocument]) -> None:
        docs = list(documents)
        if not docs:
            return
        payloads = []
        for doc in docs:
            payload = dict(doc.metadata or {})
            payload.setdefault("text", doc.text)
            payloads.append(payload)
        embeddings = [doc.embedding or self.embedding_fn(doc.text) for doc in docs]
        ids = [doc.doc_id for doc in docs]

        # Qdrant
        self.qdrant.upsert(
            collection_name=self.collection,
            points=qdrant_models.Batch(ids=ids, vectors=embeddings, payloads=payloads),
        )

        # Chroma
        chroma_collection = self.chroma.get_collection(self.collection)
        chroma_collection.upsert(ids=ids, documents=[doc.text for doc in docs], embeddings=embeddings, metadatas=payloads)

    def search(self, query: str, k: int = 5, score_threshold: float = 0.35) -> List[VectorDocument]:
        embedding = self.embedding_fn(query)
        qdrant_result = self.qdrant.search(
            collection_name=self.collection,
            query_vector=embedding,
            limit=k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        documents = [
            VectorDocument(
                doc_id=str(point.id),
                text=point.payload.get("text", ""),
                metadata=point.payload,
                embedding=point.vector,
            )
            for point in qdrant_result
        ]
        # Fallback to Chroma if needed
        if len(documents) < k:
            chroma_collection = self.chroma.get_collection(self.collection)
            results = chroma_collection.query(query_texts=[query], include=["documents", "metadatas", "embeddings"], n_results=k)
            docs = []
            for idx, doc_id in enumerate(results["ids"][0]):
                docs.append(
                    VectorDocument(
                        doc_id=doc_id,
                        text=results["documents"][0][idx],
                        metadata=results["metadatas"][0][idx],
                        embedding=results["embeddings"][0][idx],
                    )
                )
            documents.extend(docs)
        return documents[:k]

    def similarity_matrix(self, texts: Sequence[str]) -> np.ndarray:
        embeddings = np.array([self.embedding_fn(text) for text in texts])
        norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / np.clip(norm, 1e-9, None)
        return normalized @ normalized.T
