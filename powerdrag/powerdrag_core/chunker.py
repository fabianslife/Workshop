from typing import List
import re


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> List[str]:
    """
    Einfache Chunking-Funktion, die auf Wort-/Satzgrenzen achtet.
    """
    # Whitespace normalisieren
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        # Nach Möglichkeit am Satzende abschneiden
        last_period = chunk.rfind(". ")
        if last_period > chunk_size * 0.6 and end < len(text):
            chunk = chunk[: last_period + 1]
            end = start + len(chunk)
        chunks.append(chunk.strip())
        if end == len(text):
            break
        start = max(0, end - chunk_overlap)
    return [c for c in chunks if c]
