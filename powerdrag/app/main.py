import streamlit as st
from pathlib import Path
from typing import List

from powerdrag_core.config import UPLOADS_DIR, DEFAULT_LLM_MODEL, DEFAULT_EMBED_MODEL
from powerdrag_core.rag import RAGPipeline

st.set_page_config(page_title="PowerDrag - PDF Q&A", layout="wide")

st.title("PowerDrag: Local PDF Q&A (Ollama + Streamlit)")

with st.sidebar:
    st.header("Settings")
    # Preset choices tuned for CPU-only environments
    llm_options = {
        "Small (fast) - gemma2:2b": "gemma2:2b",
        "Medium (better) - mistral:7b-instruct": "mistral:7b-instruct",
    }
    # Choose default index based on current DEFAULT_LLM_MODEL
    default_llm_label = next((k for k, v in llm_options.items() if v == DEFAULT_LLM_MODEL), "Medium (better) - mistral:7b-instruct")
    llm_label = st.selectbox("LLM (CPU preset)", options=list(llm_options.keys()), index=list(llm_options.keys()).index(default_llm_label))
    llm_model = llm_options[llm_label]

    emb_options = {
        "FastEmbed (CPU, small)": "fastembed",  # forces fastembed fallback
        "Ollama: nomic-embed-text": "nomic-embed-text",
    }
    default_emb_label = next((k for k, v in emb_options.items() if v == DEFAULT_EMBED_MODEL), "FastEmbed (CPU, small)")
    emb_label = st.selectbox("Embeddings", options=list(emb_options.keys()), index=list(emb_options.keys()).index(default_emb_label))
    emb_model = emb_options[emb_label]
    top_k = st.slider("Top K", 1, 10, 5)
    chunk_size = st.slider("Chunk size", 300, 1500, 800, step=50)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 120, step=10)

    st.divider()
    st.subheader("Upload PDFs")
    uploaded = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        for up in uploaded:
            dest = UPLOADS_DIR / up.name
            with open(dest, "wb") as f:
                f.write(up.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s) to {UPLOADS_DIR}")

    if st.button("Index PDFs"):
        pdf_files = list(UPLOADS_DIR.glob("*.pdf"))
        if not pdf_files:
            st.warning("No PDFs found in uploads folder.")
        else:
            with st.spinner("Indexing PDFs... this may take a moment on first run"):
                pipeline = RAGPipeline(embed_model=emb_model, llm_model=llm_model)
                n = pipeline.index_pdfs(pdf_files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                st.success(f"Indexed {n} chunks from {len(pdf_files)} file(s).")

st.divider()

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()

question = st.text_input("Ask a question about your PDFs:")
if st.button("Ask") and question:
    with st.spinner("Retrieving and generating answer..."):
        # Recreate pipeline with current models
        st.session_state.pipeline = RAGPipeline(embed_model=emb_model, llm_model=llm_model)
        answer, sources = st.session_state.pipeline.answer(question, k=top_k)
        st.subheader("Answer")
        st.write(answer)
        st.subheader("Sources")
        for i, s in enumerate(sources, 1):
            st.markdown(f"**{i}. {s.metadata.get('source')} (chunk {s.metadata.get('chunk')}), distance: {s.distance:.3f}**")
            with st.expander("Show chunk"):
                st.write(s.content)
