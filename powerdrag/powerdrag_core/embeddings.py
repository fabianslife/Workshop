from __future__ import annotations
from typing import List, Optional
import requests
import numpy as np

from .config import OLLAMA_URL, DEFAULT_EMBED_MODEL, DEFAULT_FASTEMBED_MODEL


class Embedder:
    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_EMBED_MODEL
        self.force_fastembed = (self.model == "fastembed")
        self._fallback = None  # Lazy-Initialisierung

    def _try_ollama_embed(self, texts: List[str]) -> Optional[List[List[float]]]:
        if self.force_fastembed:
            return None
        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": self.model, "input": texts},
                timeout=60,
            )
            if resp.status_code == 200:
                data = resp.json()
                # Ollama liefert entweder {embedding: [...]} (einzeln) oder eine Liste (Batch)
                if isinstance(data, dict) and "embedding" in data:
                    return [data["embedding"]]
                if isinstance(data, dict) and "data" in data:
                    return [d["embedding"] for d in data["data"]]
                if isinstance(data, list):
                    return [d["embedding"] for d in data]
        except Exception as e:
            print(f"[embeddings] Ollama‑Embedding fehlgeschlagen: {e}")
        return None

    def _ensure_fallback(self):
        if self._fallback is None:
            # Leichtgewichtiges CPU‑Embedding‑Modell über FastEmbed
            from fastembed import TextEmbedding

            # Kleines, schnelles Modell; wird beim ersten Gebrauch heruntergeladen
            self._fallback = TextEmbedding(model_name=DEFAULT_FASTEMBED_MODEL)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        embs = self._try_ollama_embed(texts)
        if embs is not None:
            return embs
        self._ensure_fallback()
        # FastEmbed gibt einen Iterator von Vektoren zurück
        out = []
        for vec in self._fallback.embed(texts):
            try:
                out.append(vec.tolist())  # falls NumPy‑Array
            except AttributeError:
                out.append(list(vec))  # bereits Liste/iterierbar
        return out

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]
