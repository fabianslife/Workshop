from typing import List, Tuple
from pathlib import Path
from pypdf import PdfReader


def load_pdfs(filepaths: List[Path]) -> List[Tuple[str, str]]:
    """
    PDFs laden und Liste von (doc_id, text)-Tupeln zurückgeben.
    doc_id ist der Dateiname ohne Endung.
    """
    results: List[Tuple[str, str]] = []
    for fp in filepaths:
        try:
            reader = PdfReader(str(fp))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
            if text:
                results.append((fp.stem, text))
        except Exception as e:
            # Problematische Dateien überspringen, aber fortfahren
            print(f"[pdf_loader] Lesen von {fp} fehlgeschlagen: {e}")
    return results
