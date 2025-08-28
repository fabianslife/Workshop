from __future__ import annotations
from typing import List, Tuple
from pathlib import Path

from .pdf_loader import load_pdfs
from .chunker import chunk_text
from .embeddings import Embedder
from .vectorstore import ChromaStore, RetrievedDoc
from .llm import generate_answer


class RAGPipeline:
    def __init__(self, embed_model: str | None = None, llm_model: str | None = None):
        self.embedder = Embedder(embed_model)
        self.vstore = ChromaStore()
        self.llm_model = llm_model

    def index_pdfs(self, pdf_paths: List[Path], chunk_size: int = 800, chunk_overlap: int = 120) -> int:
        docs = load_pdfs(pdf_paths)
        all_chunks: List[str] = []
        all_meta = []
        for doc_id, text in docs:
            chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            all_chunks.extend(chunks)
            all_meta.extend([
                {"source": doc_id, "chunk": i}
                for i in range(len(chunks))
            ])
        if not all_chunks:
            return 0
        embeddings = self.embedder.embed_texts(all_chunks)
        self.vstore.add_texts(all_chunks, all_meta, embeddings)
        return len(all_chunks)

    def retrieve(self, question: str, k: int = 5, min_similarity: float | None = None) -> List[RetrievedDoc]:
        q_emb = self.embedder.embed_query(question)
        docs = self.vstore.similarity_search_by_vector(q_emb, k=k)
        # Cosine-Similarity aus Chroma-Distanz ableiten: sim = 1 - distance
        if min_similarity is not None:
            docs = [d for d in docs if (1.0 - d.distance) >= min_similarity]
        return docs

    def answer(self, question: str, k: int = 5, min_similarity: float | None = None) -> Tuple[str, List[RetrievedDoc]]:
        retrieved = self.retrieve(question, k=k, min_similarity=min_similarity)
        # Kontext für das LLM aufbereiten (Quellenhinweise auf Deutsch)
        context = "\n\n".join([f"[Quelle: {r.metadata.get('source')} | Chunk {r.metadata.get('chunk')}]\n{r.content}" for r in retrieved])
        answer = generate_answer(question=question, context=context, model=self.llm_model)
        return answer, retrieved
