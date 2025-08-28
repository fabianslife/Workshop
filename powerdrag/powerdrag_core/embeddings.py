from __future__ import annotations
from typing import List, Optional
import requests
import numpy as np

from .config import OLLAMA_URL, DEFAULT_EMBED_MODEL, DEFAULT_FASTEMBED_MODEL


class Embedder:
    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_EMBED_MODEL
        self.force_fastembed = (self.model == "fastembed")
        self._fallback = None  # lazy init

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
                # Ollama may return {embedding: [...]} for single or list for batch
                if isinstance(data, dict) and "embedding" in data:
                    return [data["embedding"]]
                if isinstance(data, dict) and "data" in data:
                    return [d["embedding"] for d in data["data"]]
                if isinstance(data, list):
                    return [d["embedding"] for d in data]
        except Exception as e:
            print(f"[embeddings] Ollama embed failed: {e}")
        return None

    def _ensure_fallback(self):
        if self._fallback is None:
            # Lightweight CPU-only embedding model via fastembed
            from fastembed import TextEmbedding

            # Small, fast model; downloads on first use
            self._fallback = TextEmbedding(model_name=DEFAULT_FASTEMBED_MODEL)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        embs = self._try_ollama_embed(texts)
        if embs is not None:
            return embs
        self._ensure_fallback()
        # fastembed returns an iterator of vectors
        out = []
        for vec in self._fallback.embed(texts):
            try:
                out.append(vec.tolist())  # if numpy array
            except AttributeError:
                out.append(list(vec))  # already a list/iterable
        return out

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]
