from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"

# Sicherstellen, dass Verzeichnisse existieren
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Standardmodelle
DEFAULT_LLM_MODEL = "mistral:7b-instruct"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"  # Kleines Modell, von FastEmbed unterstützt

# Ollama-Endpunkt
OLLAMA_URL = "http://localhost:11434"
