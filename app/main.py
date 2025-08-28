import streamlit as st
from pathlib import Path
from typing import List

from powerdrag_core.config import UPLOADS_DIR, DEFAULT_LLM_MODEL, DEFAULT_EMBED_MODEL
from powerdrag_core.rag import RAGPipeline

st.set_page_config(page_title="Powerbot", layout="wide")

st.title("Powerbot")

with st.sidebar:
    st.header("Einstellungen")
    # Voreinstellungen, optimiert für CPU‑only Umgebungen
    llm_options = {
        "Klein (schnell) - gemma2:2b": "gemma2:2b",
        "Mittel (besser) - mistral:7b-instruct": "mistral:7b-instruct",
    }
    # Standardauswahl anhand des aktuellen DEFAULT_LLM_MODEL bestimmen
    default_llm_label = next((k for k, v in llm_options.items() if v == DEFAULT_LLM_MODEL), "Medium (better) - mistral:7b-instruct")
    # Falls die englische Beschriftung oben nicht gefunden wird, fallbacken wir auf den Index der Liste
    if default_llm_label not in llm_options:
        default_llm_label = list(llm_options.keys())[0]
    llm_label = st.selectbox("LLM (CPU‑Voreinstellung)", options=list(llm_options.keys()), index=list(llm_options.keys()).index(default_llm_label))
    llm_model = llm_options[llm_label]

    emb_options = {
        "FastEmbed (CPU, klein)": "fastembed",  # erzwingt FastEmbed‑Fallback
        "Ollama: nomic-embed-text": "nomic-embed-text",
    }
    default_emb_label = next((k for k, v in emb_options.items() if v == DEFAULT_EMBED_MODEL), "FastEmbed (CPU, klein)")
    if default_emb_label not in emb_options:
        default_emb_label = list(emb_options.keys())[0]
    emb_label = st.selectbox("Einbettungen (Embeddings)", options=list(emb_options.keys()), index=list(emb_options.keys()).index(default_emb_label))
    emb_model = emb_options[emb_label]
    top_k = st.slider("Top K", 1, 10, 5)
    chunk_size = st.slider("Chunk‑Größe", 300, 1500, 800, step=50)
    chunk_overlap = st.slider("Chunk‑Überlappung", 0, 400, 120, step=10)
    similarity_threshold = st.slider("Schwellenwert (Cosinus‑Ähnlichkeit)", 0.0, 1.0, 0.3, step=0.01, help="Nur Treffer mit Cosinus‑Ähnlichkeit ≥ Schwellenwert werden berücksichtigt")

    st.divider()
    st.subheader("PDFs hochladen")
    uploaded = st.file_uploader("Eine oder mehrere PDFs hochladen", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        for up in uploaded:
            dest = UPLOADS_DIR / up.name
            with open(dest, "wb") as f:
                f.write(up.getbuffer())
        st.success(f"Gespeichert: {len(uploaded)} Datei(en) in {UPLOADS_DIR}")

    if st.button("PDFs indexieren"):
        pdf_files = list(UPLOADS_DIR.glob("*.pdf"))
        if not pdf_files:
            st.warning("Keine PDFs im Upload‑Ordner gefunden.")
        else:
            with st.spinner("Indiziere PDFs … beim ersten Lauf kann es etwas dauern"):
                pipeline = RAGPipeline(embed_model=emb_model, llm_model=llm_model)
                n = pipeline.index_pdfs(pdf_files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                st.success(f"Indiziert: {n} Chunks aus {len(pdf_files)} Datei(en).")

st.divider()

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()

question = st.text_input("Stellen Sie eine Frage zu Ihren PDFs:")
if st.button("Fragen") and question:
    with st.spinner("Relevante Stellen werden gesucht und die Antwort wird generiert …"):
        # Pipeline mit den aktuellen Modellen neu erstellen
        st.session_state.pipeline = RAGPipeline(embed_model=emb_model, llm_model=llm_model)
        # Abwärtskompatibel: Falls eine ältere RAGPipeline-Version ohne min_similarity geladen ist
        try:
            answer, sources = st.session_state.pipeline.answer(question, k=top_k, min_similarity=similarity_threshold)
        except TypeError:
            answer, sources = st.session_state.pipeline.answer(question, k=top_k)
        st.subheader("Antwort")
        st.write(answer)
        st.subheader("Quellen")
        for i, s in enumerate(sources, 1):
            st.markdown(f"**{i}. {s.metadata.get('source')} (Chunk {s.metadata.get('chunk')}), Distanz: {s.distance:.3f}**")
            with st.expander("Chunk anzeigen"):
                st.write(s.content)
