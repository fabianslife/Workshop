from __future__ import annotations
import requests
from typing import Optional

from .config import OLLAMA_URL, DEFAULT_LLM_MODEL


def build_prompt(context: str, question: str) -> str:
    return (
        "You are a helpful assistant. Use ONLY the provided context to answer the question. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def generate_answer(question: str, context: str, model: Optional[str] = None, temperature: float = 0.1, max_tokens: int = 512) -> str:
    model = model or DEFAULT_LLM_MODEL
    prompt = build_prompt(context, question)
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "options": {"temperature": temperature, "num_predict": max_tokens},
                "stream": False,
            },
            timeout=120,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("response", "")
        else:
            return f"[LLM-Fehler {resp.status_code}] {resp.text}"
    except Exception as e:
        return f"[LLM-Anfrage fehlgeschlagen] {e}"
