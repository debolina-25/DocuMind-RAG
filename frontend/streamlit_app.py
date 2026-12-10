
import os
import sys
from pathlib import Path

import streamlit as st

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="DocuMind | Ask your PDFs",
    page_icon="📚",
    layout="wide",
)

# Read Streamlit Community Cloud secrets.
# Local runs continue to use .env.
try:
    if not os.getenv("GEMINI_API_KEY") and "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

    if "LLM_MODEL" in st.secrets:
        os.environ["LLM_MODEL"] = st.secrets["LLM_MODEL"]

except Exception:
    pass

# Import only after environment secrets are loaded.
from app.config import UPLOAD_DIR
from app.rag.pipeline import (
    answer_question,
    analyze_document_information_gain,
    build_index,
)

st.title("📚 DocuMind")

st.caption(
    "An AI-powered document assistant with retrieval, "
    "structured data extraction and numerical analysis."
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("Your documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="For this public demo, use non-sensitive documents only.",
    )

    if st.button(
        "Upload and index documents",
        type="primary",
        use_container_width=True,
    ):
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

                with st.spinner(
                    "Extracting text, creating embeddings and building FAISS index..."
                ):
                    stats = build_index(saved_paths)

                st.session_state["documind_indexed"] = True
                st.session_state["documind_files"] = stats["indexed_files"]
                st.session_state["documind_messages"] = []

                st.success(
                    f"Indexed {stats['pages_extracted']} pages "
                    f"into {stats['chunks_created']} chunks."
                )

            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if st.session_state.get("documind_indexed"):
        st.success("Index ready")

        for filename in st.session_state.get("documind_files", []):
            st.caption(f"📄 {filename}")

    st.divider()

    top_k = st.slider(
        "Retrieved passages (top-k)",
        min_value=1,
        max_value=8,
        value=8,
    )

    st.caption(
        "Uploaded PDFs and FAISS index use temporary hosting storage "
        "and may be cleared on restart."
    )

    if st.button("Clear chat", use_container_width=True):
        st.session_state["documind_messages"] = []


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "documind_messages" not in st.session_state:
    st.session_state["documind_messages"] = []

if "documind_mode" not in st.session_state:
    st.session_state["documind_mode"] = "Ask PDFs"


# --------------------------------------------------
# MODE SELECTOR
# --------------------------------------------------

st.subheader("Choose your workspace")

mode = st.radio(
    "Workspace",
    ["Ask PDFs", "Information Gain Analysis"],
    horizontal=True,
    key="documind_mode",
)

if mode == "Ask PDFs":

    st.info(
        "Ask questions about your uploaded documents. "
        "DocuMind retrieves relevant passages and generates cited answers."
    )

    # Display previous chat messages
    for message in st.session_state["documind_messages"]:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("Retrieved evidence and citations"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['filename']} · Page {source['page']}**"
                        )

                        st.caption(
                            f"FAISS distance: {source['score']:.4f} "
                            f"· {source['chunk_id']}"
                        )

                        st.write(source["text"])

    question = st.chat_input(
        "Ask a question about your indexed PDFs...",
        disabled=not st.session_state.get("documind_indexed", False),
    )

    if question:

        st.session_state["documind_messages"].append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner(
                    "Retrieving evidence and generating your answer..."
                ):
                    result = answer_question(question, top_k=top_k)

                st.markdown(result["answer"])

                if result["sources"]:
                    with st.expander(
                        "Retrieved evidence and citations",
                        expanded=True,
                    ):
                        for source in result["sources"]:
                            st.markdown(
                                f"**{source['filename']} · Page {source['page']}**"
                            )

                            st.caption(
                                f"FAISS distance: {source['score']:.4f} "
                                f"· {source['chunk_id']}"
                            )

                            st.write(source["text"])

                st.session_state["documind_messages"].append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )

            except Exception as exc:
                st.error(str(exc))

                st.session_state["documind_messages"].append(
                    {
                        "role": "assistant",
                        "content": str(exc),
                    }
                )


# --------------------------------------------------
# INFORMATION GAIN ANALYSIS
# --------------------------------------------------

elif mode == "Information Gain Analysis":

    st.info(
        "Extract a categorical dataset from your indexed PDFs "
        "and calculate entropy and information gain using Python."
    )

    analysis_question = st.text_input(
        "Describe the dataset you want to analyze",
        placeholder=(
            "Calculate entropy and information gain for the PlayTennis dataset"
        ),
        disabled=not st.session_state.get("documind_indexed", False),
    )

    run_analysis = st.button(
        "Run Information Gain Analysis",
        type="primary",
        disabled=(
            not st.session_state.get("documind_indexed", False)
            or not analysis_question.strip()
        ),
    )

    if run_analysis:

        try:
            with st.spinner(
                "Retrieving passages, extracting records and calculating..."
            ):
                result = analyze_document_information_gain(
                    analysis_question,
                    top_k=top_k,
                )

            analysis = result["analysis"]

            st.subheader("Analysis Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Records extracted",
                analysis["record_count"],
            )

            col2.metric(
                "Class categories",
                len(analysis["class_counts"]),
            )

            col3.metric(
                "Dataset Entropy",
                f"{analysis['entropy']:.4f}",
            )

            st.subheader("Class Distribution")

            st.json(analysis["class_counts"])

            st.subheader("Information Gain")

            gain_rows = [
                {
                    "Attribute": attribute,
                    "Information Gain": round(value, 4),
                }
                for attribute, value in analysis["information_gain"].items()
            ]

            st.dataframe(
                gain_rows,
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Extracted Dataset")

            st.dataframe(
                result["records_used"],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Retrieved Evidence")

            with st.expander("View PDF passages used for extraction"):
                for source in result["sources"]:
                    st.markdown(
                        f"**{source['filename']} · Page {source['page']}**"
                    )

                    st.caption(
                        f"FAISS distance: {source['score']:.4f} "
                        f"· {source['chunk_id']}"
                    )

                    st.write(source["text"])

            st.success(
                "Calculations completed using the Python information-gain engine."
            )

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "DocuMind | PDF Retrieval · Gemini · Hugging Face · FAISS · Python"
)
