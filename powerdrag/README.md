# PowerDrag: Local PDF Q&A with Ollama + Streamlit

PowerDrag is a minimal, modular RAG (Retrieval-Augmented Generation) app for workshops.
It runs locally, uses Ollama for generation and (optionally) embeddings, and provides a simple Streamlit UI for uploading PDFs and querying them.

## Features
- Local LLM via Ollama (default: `llama3.1`)
- Embeddings via Ollama (default: `nomic-embed-text`) with automatic fallback to `sentence-transformers` if needed
- Local vector store via ChromaDB (on-disk persistent)
- Modular architecture to extend or replace components

## Project Structure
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

## Prerequisites
- Python 3.10+
- Ollama installed and running locally: https://ollama.com/download
- Pull models you want to use (recommended):
  ```bash
  ollama pull llama3.1
  ollama pull nomic-embed-text
  ```

## Setup (Windows PowerShell)
```powershell
# From the project root (the folder containing this README.md)
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# Run the app
streamlit run app/main.py
```

If you don't have `nomic-embed-text` pulled or Ollama embeddings fail, the app will fall back to `sentence-transformers` (downloads a small model on first use).

## Usage
1. Open the app in your browser (Streamlit will show the URL, usually http://localhost:8501)
2. In the sidebar:
   - Choose the LLM and embedding model (or keep defaults)
   - Upload one or more PDF files
   - Click "Index PDFs" to build/update the vector store
3. Ask a question in the main input. The app retrieves top chunks and responds using the LLM.

## Extending
- Swap chunking strategy in `powerdrag_core/chunker.py`
- Replace vector store in `powerdrag_core/vectorstore.py`
- Customize prompts in `powerdrag_core/rag.py`
- Add tools or function-calling in `powerdrag_core/llm.py`

## Troubleshooting
- Ensure Ollama is running: http://localhost:11434
- Pre-pull models to avoid first-call latency: `ollama pull llama3.1` and `ollama pull nomic-embed-text`
- If Chroma errors on persistence, delete the `data/index/` directory (it will rebuild on next index)
