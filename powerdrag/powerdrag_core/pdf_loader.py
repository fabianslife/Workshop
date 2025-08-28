from typing import List, Tuple
from pathlib import Path
from pypdf import PdfReader


def load_pdfs(filepaths: List[Path]) -> List[Tuple[str, str]]:
    """
    Load PDFs and return list of (doc_id, text) tuples.
    doc_id is the filename without extension.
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
            # Skip problematic files but continue
            print(f"[pdf_loader] Failed to read {fp}: {e}")
    return results
