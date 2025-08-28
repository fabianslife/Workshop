from __future__ import annotations
import requests
from typing import Optional

from .config import OLLAMA_URL, DEFAULT_LLM_MODEL


def build_prompt(context: str, question: str) -> str:
    return (
        "Du bist ein hilfreicher Assistent. Beantworte die Frage AUSSCHLIESSLICH anhand des bereitgestellten Kontextes. "
        "Wenn die Antwort nicht im Kontext enthalten ist, sage ausdrücklich: 'Ich weiß es nicht'.\n\n"
        f"Kontext:\n{context}\n\n"
        f"Frage: {question}\n\n"
        "Antwort (auf Deutsch):"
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
