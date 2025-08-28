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
app/
  main.py                  # Streamlit UI
powerdrag_core/
  __init__.py
  config.py                # App-Konfiguration & Defaults
  pdf_loader.py            # PDF -> Rohtext
  chunker.py               # Chunking
  embeddings.py            # Embedding-Provider (Ollama + Fallback)
  vectorstore.py           # ChromaDB-Wrapper
  llm.py                   # Ollama-Wrapper für Generierung
  rag.py                   # Retrieve + Generate Pipeline
data/
  uploads/                 # Hochgeladene PDFs
  index/                   # Persistenter ChromaDB-Store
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

## Ollama installieren und Modelle laden

### Ollama installieren
- **Windows**: Installer von https://ollama.com/download herunterladen und ausführen. Ollama läuft anschließend im Hintergrund.
- **macOS**:
  - Mit Homebrew: `brew install ollama`
  - Oder: DMG von https://ollama.com/download installieren
- **Linux**: 
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```

### Ollama starten und prüfen
- Start (optional, meist automatisch als Dienst):
  ```bash
  ollama serve
  ```
- Prüfung, ob der Dienst läuft (sollte 200 liefern):
  ```bash
  curl http://localhost:11434/api/tags
  ```

### Benötigte Modelle laden
- Empfohlene CPU‑Modelle (können je nach Bedarf angepasst werden):
  ```bash
  # LLMs
  ollama pull gemma2:2b
  ollama pull mistral:7b-instruct

  # Embeddings
  ollama pull nomic-embed-text
  ```
- Die Auswahl des genutzten Modells erfolgt in der App‑Seitenleiste. Falls `nomic-embed-text` nicht verfügbar ist, verwendet die App automatisch FastEmbed als Fallback.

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

## Schritt-für-Schritt: Python, VS Code, venv, Requirements, App in VS Code starten (Windows)

1) Python installieren
- Lade Python 3.10+ von https://www.python.org/downloads/windows/ herunter und installiere es.
- Wähle im Installer „Add Python to PATH“.

2) Visual Studio Code installieren
- Lade VS Code von https://code.visualstudio.com/ herunter und installiere es.
- Empfohlene Erweiterungen: „Python“ (Microsoft), „Pylance“.

3) Projekt in VS Code öffnen
- VS Code → File → Open Folder… → wähle den Projektordner mit diesem README, z. B. `.../Workshop/`.

4) Virtuelle Umgebung (venv) erstellen und aktivieren
- VS Code Terminal: Terminal → New Terminal (PowerShell).
- Im Projektwurzelordner:
  ```powershell
  python -m venv .venv
  . .venv\Scripts\Activate.ps1
  ```
- Falls PowerShell blockiert: Terminal als Administrator → temporär erlauben:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```

5) Abhängigkeiten installieren
- Wenn du im Ordner `Workshop/` bist und `requirements.txt` unter `powerdrag/` liegt:
  ```powershell
  .\.venv\Scripts\pip install -r powerdrag\requirements.txt
  ```
- Alternativ, wenn du im Unterordner `powerdrag/` arbeitest:
  ```powershell
  .\.venv\Scripts\pip install -r requirements.txt
  ```

6) App aus VS Code starten
- Variante A (unabhängig vom PATH, von `Workshop/` aus):
  ```powershell
  .\.venv\Scripts\python -m streamlit run powerdrag\app\main.py
  ```
- Variante B (wenn Terminal im Unterordner `powerdrag/` geöffnet ist):
  ```powershell
  .\.venv\Scripts\python -m streamlit run app\main.py
  ```
- Die Konsole zeigt die URL (typisch: http://localhost:8501). Klicke darauf.

7) Optional: Start über den Debug‑Button (launch.json)
- VS Code: Run and Debug → Create a launch.json → Python.
- Beispielkonfiguration:
  ```json
  {
    "version": "0.2.0",
    "configurations": [
      {
        "name": "Streamlit (root: Workshop)",
        "type": "python",
        "request": "launch",
        "module": "streamlit",
        "args": ["run", "powerdrag/app/main.py"],
        "console": "integratedTerminal",
        "justMyCode": true
      }
    ]
  }
  ```

### Troubleshooting (häufige Probleme)
- „streamlit nicht gefunden“: Mit `python -m streamlit …` starten oder Streamlit in der venv installieren:
  ```powershell
  .\.venv\Scripts\pip install streamlit
  ```
- „File does not exist: main.py“: Von `Workshop/` aus den Pfad `powerdrag\app\main.py` verwenden.
- ChromaDB‑Fehler: Bitte die genaue Fehlermeldung mitteilen; ggf. Abhängigkeitsversionen anpassen.
- LLM gibt keine Antwort: Prüfe, ob Ollama läuft und ein Modell gepulled ist (z. B. `mistral:7b-instruct`, `gemma2:2b`, `nomic-embed-text`).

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
