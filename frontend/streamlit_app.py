import os
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="DocuMind | Ask your PDFs", page_icon="📚", layout="wide")

# Read Streamlit Community Cloud secrets; local runs continue to use .env.
try:
    if not os.getenv("LLM_API_KEY") and "LLM_API_KEY" in st.secrets:
        os.environ["LLM_API_KEY"] = st.secrets["LLM_API_KEY"]
    if "LLM_BASE_URL" in st.secrets:
        os.environ["LLM_BASE_URL"] = st.secrets["LLM_BASE_URL"]
    if "LLM_MODEL" in st.secrets:
        os.environ["LLM_MODEL"] = st.secrets["LLM_MODEL"]
except Exception:
    pass

# Import settings and the RAG pipeline only after environment secrets are loaded.
from app.config import UPLOAD_DIR
from app.rag.pipeline import answer_question, build_index

st.title("📚 DocuMind")
st.caption("Upload PDFs, ask questions, and inspect the passages used to answer.")

with st.sidebar:
    st.header("Your documents")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True,
                                      help="For this public demo, use non-sensitive documents only.")
    if st.button("Upload and index documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Choose at least one PDF first.")
        else:
            try:
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                saved_paths = []
                for uploaded in uploaded_files:
                    safe_name = Path(uploaded.name).name
                    destination = UPLOAD_DIR / safe_name
                    destination.write_bytes(uploaded.getvalue())
                    saved_paths.append(destination)
                with st.spinner("Extracting text, creating embeddings and building FAISS index..."):
                    stats = build_index(saved_paths)
                st.session_state["documind_indexed"] = True
                st.session_state["documind_files"] = stats["indexed_files"]
                st.session_state["documind_messages"] = []
                st.success(f"Indexed {stats['pages_extracted']} pages into {stats['chunks_created']} chunks.")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if st.session_state.get("documind_indexed"):
        st.success("Index ready")
        for filename in st.session_state.get("documind_files", []):
            st.caption(f"📄 {filename}")
    st.divider()
    top_k = st.slider("Retrieved passages (top-k)", 1, 8, 4)
    st.caption("Uploaded PDFs and FAISS index use temporary hosting storage and may be cleared on restart.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state["documind_messages"] = []

if "documind_messages" not in st.session_state:
    st.session_state["documind_messages"] = []

for message in st.session_state["documind_messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved evidence and citations"):
                for source in message["sources"]:
                    st.markdown(f"**{source['filename']} · Page {source['page']}**")
                    st.caption(f"FAISS distance: {source['score']:.4f} · {source['chunk_id']}")
                    st.write(source["text"])

question = st.chat_input("Ask a question about your indexed PDFs...",
                         disabled=not st.session_state.get("documind_indexed", False))
if question:
    st.session_state["documind_messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving evidence and generating your answer..."):
                result = answer_question(question, top_k=top_k)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("Retrieved evidence and citations", expanded=True):
                    for source in result["sources"]:
                        st.markdown(f"**{source['filename']} · Page {source['page']}**")
                        st.caption(f"FAISS distance: {source['score']:.4f} · {source['chunk_id']}")
                        st.write(source["text"])
            st.session_state["documind_messages"].append({"role": "assistant", "content": result["answer"],
                                                           "sources": result["sources"]})
        except Exception as exc:
            st.error(str(exc))
            st.session_state["documind_messages"].append({"role": "assistant", "content": str(exc)})
