# PowerDrag: Lokales PDF‑Q&A mit Ollama + Streamlit

PowerDrag ist eine minimale, modulare RAG‑App (Retrieval‑Augmented Generation) für Workshops.
Sie läuft lokal, nutzt Ollama für Generierung und (optional) Embeddings und bietet eine einfache Streamlit‑UI zum Hochladen und Abfragen von PDFs.

## Funktionen
- Lokales LLM über Ollama (CPU‑freundliche Presets verfügbar)
- Embeddings über Ollama (`nomic-embed-text`) mit automatischem Fallback auf FastEmbed (CPU, klein)
- Lokaler Vektor‑Index via ChromaDB (persistente Speicherung auf Disk)
- Modulare Architektur zum einfachen Austauschen/Erweitern von Komponenten

## Projektstruktur
```
powerdrag/
  app/
    main.py                  # Streamlit UI
  powerdrag_core/
    __init__.py
    config.py                # App configuration & defaults
    pdf_loader.py            # PDF -> raw text
    chunker.py               # Text chunking
    embeddings.py            # Embedding providers (Ollama + fallback)
    vectorstore.py           # ChromaDB vector store wrapper
    llm.py                   # Ollama chat/generation wrapper
    rag.py                   # Retrieve + Generate pipeline
  data/
    uploads/                 # Uploaded PDFs
    index/                   # ChromaDB persistent store
  requirements.txt
  README.md
```

## Voraussetzungen
- Python 3.10+
- Ollama lokal installiert und gestartet: https://ollama.com/download
- Empfohlene Modelle vorab laden (Beispiele, CPU‑freundlich):
  ```bash
  ollama pull gemma2:2b
  ollama pull mistral:7b-instruct
  ollama pull nomic-embed-text
  ```

## Installation (Windows PowerShell)
```powershell
# From the project root (the folder containing this README.md)
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# Run the app
streamlit run app/main.py
```

Wenn `nomic-embed-text` nicht verfügbar ist oder Ollama‑Embeddings fehlschlagen, fällt die App automatisch auf FastEmbed (CPU, kleines Modell) zurück.

## Nutzung
1. Öffnen Sie die App im Browser (Streamlit zeigt die URL an, i. d. R. http://localhost:8501).
2. In der Seitenleiste:
   - LLM und Embedding‑Modell auswählen (oder Standard beibehalten)
   - Eine oder mehrere PDF‑Dateien hochladen
   - Auf „Index PDFs“ klicken, um den Vektor‑Index zu erstellen/aktualisieren
3. Frage im Eingabefeld stellen. Die App holt die relevantesten Text‑Chunks und generiert eine Antwort mit dem gewählten LLM.

## Erweiterung
- Chunking‑Strategie in `powerdrag_core/chunker.py` anpassen/tauschen
- Vektor‑Store in `powerdrag_core/vectorstore.py` ersetzen
- Prompts/Antwortaufbau in `powerdrag_core/rag.py` anpassen
- Tools oder Function‑Calling in `powerdrag_core/llm.py` ergänzen

## Problemlösung
- Prüfen, ob Ollama läuft: http://localhost:11434
- Modelle vorab laden, um Latenz beim ersten Aufruf zu vermeiden: z. B. `ollama pull gemma2:2b`, `ollama pull mistral:7b-instruct`, `ollama pull nomic-embed-text`
- Bei Chroma‑Persistenzfehlern den Ordner `data/index/` löschen (neuaufbau beim nächsten Index)
- PDFs liegen in `data/uploads/`. Nur dort befindliche Dateien werden indexiert.
