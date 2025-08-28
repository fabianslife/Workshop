from __future__ import annotations
from typing import List, Dict, Any
from dataclasses import dataclass
import chromadb
from chromadb.config import Settings
from pathlib import Path

from .config import INDEX_DIR


@dataclass
class RetrievedDoc:
    content: str
    metadata: Dict[str, Any]
    distance: float


class ChromaStore:
    def __init__(self, collection_name: str = "powerdrag"):
        # Persistenter Chroma‑Client; Index wird in INDEX_DIR abgelegt
        self.client = chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings())
        # Sammlung erzeugen oder abrufen
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def clear(self):
        # Alle Einträge entfernen
        self.collection.delete(where={})

    def add_texts(self, texts: List[str], metadatas: List[Dict[str, Any]], embeddings: List[List[float]]):
        # Einfache deterministische IDs pro (Dokument, Chunk)
        ids = [f"doc_{i}_{hash(m['source']) % 10_000_000}_{hash(text) % 10_000_000}" for i, (m, text) in enumerate(zip(metadatas, texts))]
        self.collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    def similarity_search_by_vector(self, query_emb: List[float], k: int = 5) -> List[RetrievedDoc]:
        # Ähnlichkeitssuche per Vektorabfrage
        res = self.collection.query(query_embeddings=[query_emb], n_results=k, include=["distances", "metadatas", "documents"])
        docs = []
        for i in range(len(res["documents"][0])):
            docs.append(
                RetrievedDoc(
                    content=res["documents"][0][i],
                    metadata=res["metadatas"][0][i],
                    distance=res["distances"][0][i],
                )
            )
        return docs
