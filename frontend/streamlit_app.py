import os
import sys
from html import escape
from pathlib import Path
from uuid import uuid4

import streamlit as st


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="DocuMind | Ask your PDFs",
    page_icon="📚",
    layout="wide",
)


# --------------------------------------------------
# ENVIRONMENT VARIABLES / STREAMLIT SECRETS
# --------------------------------------------------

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

from app.config import get_workspace_dirs

from app.rag.pipeline import (
    answer_question,
    analyze_document_information_gain,
    build_index,
)


# --------------------------------------------------
# UI CONFIGURATION
# --------------------------------------------------

STYLESHEET = Path(__file__).with_name("styles.css")

NAV_LABELS = {
    "Ask PDFs": ":material/forum: Ask PDFs",
    "Information Gain Analysis": ":material/monitoring: Information Gain",
}

AVATARS = {
    "user": ":material/person:",
    "assistant": ":material/auto_awesome:",
}


# --------------------------------------------------
# UI HELPERS
# Everything from documents or the model is passed
# through escape() before it goes into HTML.
# --------------------------------------------------

def load_styles():
    st.html(
        f"<style>{STYLESHEET.read_text(encoding='utf-8')}</style>"
    )


def page_header(title, subtitle, css_class="dm-header"):
    st.html(
        f'<div class="{css_class}">'
        f"<h1>{title}</h1>"
        f"<p>{subtitle}</p>"
        "</div>"
    )


def source_card(source):
    return (
        '<div class="dm-source">'
        '<div class="dm-source-head">'
        f'<span>{escape(str(source["filename"]))}</span>'
        f'<span class="dm-page">Page {source["page"]}</span>'
        "</div>"
        '<div class="dm-meta">'
        f'<span>FAISS distance: {source["score"]:.4f}</span>'
        f'<span>Chunk ID: {escape(str(source["chunk_id"]))}</span>'
        "</div>"
        f'<div class="dm-text">{escape(source["text"])}</div>'
        "</div>"
    )


def chat_sources(sources, expanded=False):
    with st.expander(
        "Retrieved evidence and citations",
        expanded=expanded,
        icon=":material/library_books:",
    ):
        st.html(
            "".join(source_card(source) for source in sources)
        )


def kpi_cards(analysis):

    icons = {
        "records": '<path d="M4 6h16M4 12h16M4 18h16"/>',

        "classes": (
            '<path d="M4 4h7v7H4zM13 4h7v7h-7z'
            'M4 13h7v7H4zM13 13h7v7h-7z"/>'
        ),

        "entropy": (
            '<path d="M3 12h4l3-8 4 16 3-8h4"/>'
        ),
    }

    cards = [
        (
            "records",
            "#8B5CF6",
            "Records Extracted",
            analysis["record_count"],
        ),
        (
            "classes",
            "#6366F1",
            "Class Categories",
            len(analysis["class_counts"]),
        ),
        (
            "entropy",
            "#22D3EE",
            "Dataset Entropy",
            f"{analysis['entropy']:.4f}",
        ),
    ]

    html = "".join(
        f'<div class="dm-kpi" style="--accent:{color}">'
        f'<svg viewBox="0 0 24 24" aria-hidden="true">'
        f'{icons[icon]}'
        "</svg>"
        f"<div><small>{label}</small><strong>{value}</strong></div>"
        "</div>"
        for icon, color, label, value in cards
    )

    # st.markdown keeps inline SVG, which st.html strips out.

    st.markdown(
        f'<div class="dm-kpis">{html}</div>',
        unsafe_allow_html=True,
    )


def bar_row(label, fraction, value_text):

    width = max(0.0, min(fraction, 1.0)) * 100

    label = escape(str(label))

    return (
        f'<div class="dm-bar" title="{label}: {value_text}">'
        f'<div class="dm-bar-label">{label}</div>'
        f'<div class="dm-track">'
        f'<div class="dm-fill" style="width:{width:.2f}%"></div>'
        "</div>"
        f'<div class="dm-bar-value">{value_text}</div>'
        "</div>"
    )


def gain_chart(information_gain, target):

    # Largest gain first.
    # max() hides "-0.0000" caused by float rounding.

    ranked = sorted(
        (
            (name, max(0.0, value))
            for name, value in information_gain.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    largest = ranked[0][1] or 1.0

    rows = "".join(
        bar_row(name, value / largest, f"{value:.4f}")
        for name, value in ranked
    )

    st.html(
        '<div class="dm-panel">'
        "<h3>Information Gain</h3>"
        f"<p>Bits of uncertainty about {escape(str(target))} "
        "removed by each attribute. "
        "Bar length is relative to the largest gain.</p>"
        f"{rows}"
        "</div>"
    )


def class_chart(class_counts):

    total = sum(class_counts.values())

    rows = "".join(
        bar_row(
            name,
            count / total,
            f"{count} ({count / total:.1%})",
        )
        for name, count in class_counts.items()
    )

    st.html(
        '<div class="dm-panel dm-classes">'
        "<h3>Class Distribution</h3>"
        f"<p>Share of {total} records in each class.</p>"
        f"{rows}"
        "</div>"
    )


# --------------------------------------------------
# LOAD STYLES
# --------------------------------------------------

load_styles()


# --------------------------------------------------
# SESSION STATE AND WORKSPACE ISOLATION
# --------------------------------------------------

if "documind_messages" not in st.session_state:
    st.session_state["documind_messages"] = []


if "documind_mode" not in st.session_state:
    st.session_state["documind_mode"] = "Ask PDFs"


# Every Streamlit session gets its own workspace ID.

if "documind_workspace_id" not in st.session_state:
    st.session_state["documind_workspace_id"] = str(uuid4())


workspace_id = st.session_state["documind_workspace_id"]


# Create separate upload and index directories
# for this session.

UPLOAD_DIR, INDEX_DIR = get_workspace_dirs(workspace_id)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="dm-brand">'
        '<div class="dm-logo">'
        '<svg width="22" height="22" viewBox="0 0 24 24" '
        'fill="none" stroke="#fff" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 3h8l4 4v14H6z"/>'
        '<path d="M14 3v4h4M9 12h6M9 16h4"/>'
        "</svg>"
        "</div>"
        "<div>"
        '<div class="dm-name">DocuMind</div>'
        '<div class="dm-tagline">'
        "Intelligence from every document."
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Workspace",
        list(NAV_LABELS),
        format_func=NAV_LABELS.get,
        key="documind_mode",
        label_visibility="collapsed",
    )

    st.html(
        '<div class="dm-side-title">Your documents</div>'
    )

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="For this public demo, use non-sensitive documents only.",
    )

    # --------------------------------------------------
    # UPLOAD AND INDEX DOCUMENTS
    # --------------------------------------------------

    if st.button(
        "Upload and index documents",
        type="primary",
        icon=":material/upload_file:",
        width="stretch",
    ):

        if not uploaded_files:

            st.warning("Choose at least one PDF first.")

        else:

            try:

                UPLOAD_DIR.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                saved_paths = []

                for uploaded in uploaded_files:

                    safe_name = Path(uploaded.name).name

                    destination = UPLOAD_DIR / safe_name

                    destination.write_bytes(
                        uploaded.getvalue()
                    )

                    saved_paths.append(destination)

                with st.spinner(
                    "Extracting text, creating embeddings "
                    "and building FAISS index..."
                ):

                    stats = build_index(
                        saved_paths,
                        workspace_id,
                    )

                st.session_state["documind_indexed"] = True

                st.session_state["documind_files"] = (
                    stats["indexed_files"]
                )

                st.session_state["documind_messages"] = []

                st.success(
                    f"Indexed {stats['pages_extracted']} pages "
                    f"into {stats['chunks_created']} chunks."
                )

            except Exception as exc:

                st.error(f"Indexing failed: {exc}")

    # --------------------------------------------------
    # INDEX STATUS
    # --------------------------------------------------

    indexed = st.session_state.get(
        "documind_indexed",
        False,
    )

    st.html(
        '<div class="dm-status ready"><i></i>Index ready</div>'
        if indexed
        else '<div class="dm-status">'
        "<i></i>No documents indexed yet"
        "</div>"
    )

    if indexed:

        st.html(
            "".join(
                '<div class="dm-file">'
                "<b>PDF</b>"
                f"<span>{escape(name)}</span>"
                "</div>"
                for name in st.session_state.get(
                    "documind_files",
                    [],
                )
            )
        )

    # --------------------------------------------------
    # SETTINGS
    # --------------------------------------------------

    st.html(
        '<div class="dm-side-title">Settings</div>'
    )

    top_k = st.slider(
        "Retrieved passages (top-k)",
        min_value=1,
        max_value=8,
        value=8,
    )

    if st.button(
        "Clear chat",
        icon=":material/delete_sweep:",
        width="stretch",
    ):

        st.session_state["documind_messages"] = []

    st.caption(
        "Uploaded PDFs and FAISS index use temporary hosting storage "
        "and may be cleared on restart."
    )

    st.html(
        '<div class="dm-stack">'
        "<span>Gemini</span>"
        "<span>Hugging Face</span>"
        "<span>FAISS</span>"
        "<span>Python</span>"
        "</div>"
    )


# --------------------------------------------------
# ASK PDFs
# --------------------------------------------------

if mode == "Ask PDFs":

    # The input is pinned to the bottom of the page.
    # Reading it first lets the welcome screen disappear
    # as soon as the first question is sent.

    question = st.chat_input(
        "Ask a question about your indexed PDFs...",
        disabled=not indexed,
    )

    if st.session_state["documind_messages"] or question:

        page_header(
            "Chat with your documents.",
            "Ask questions. Discover insights. Find answers.",
        )

    else:

        page_header(
            "Chat with your documents.",
            "Ask questions. Discover insights. Find answers.",
            css_class="dm-hero",
        )

        if indexed:

            st.html(
                '<div class="dm-note">'
                "Your documents are indexed. "
                "Type your first question below."
                "</div>"
            )

        else:

            st.html(
                '<div class="dm-steps">'
                '<div class="dm-step">'
                "<em>1</em><b>Add your PDFs</b>"
                "Choose one or more files in the sidebar."
                "</div>"
                '<div class="dm-step">'
                "<em>2</em><b>Index them</b>"
                "Select Upload and index documents."
                "</div>"
                '<div class="dm-step">'
                "<em>3</em><b>Ask anything</b>"
                "Get answers with the passages and page numbers behind them."
                "</div>"
                "</div>"
            )

    # --------------------------------------------------
    # DISPLAY PREVIOUS CHAT MESSAGES
    # --------------------------------------------------

    for number, message in enumerate(
        st.session_state["documind_messages"]
    ):

        with st.container(
            key=f"msg_{message['role']}_{number}"
        ):

            with st.chat_message(
                message["role"],
                avatar=AVATARS[message["role"]],
            ):

                st.markdown(message["content"])

                if message.get("sources"):

                    chat_sources(
                        message["sources"]
                    )

    # --------------------------------------------------
    # PROCESS USER QUESTION
    # --------------------------------------------------

    if question:

        st.session_state["documind_messages"].append(
            {
                "role": "user",
                "content": question,
            }
        )

        number = (
            len(st.session_state["documind_messages"]) - 1
        )

        with st.container(
            key=f"msg_user_{number}"
        ):

            with st.chat_message(
                "user",
                avatar=AVATARS["user"],
            ):

                st.markdown(question)

        with st.container(
            key=f"msg_assistant_{number + 1}"
        ):

            with st.chat_message(
                "assistant",
                avatar=AVATARS["assistant"],
            ):

                try:

                    with st.spinner(
                        "Retrieving evidence and generating your answer..."
                    ):

                        result = answer_question(
                            question,
                            workspace_id=workspace_id,
                            top_k=top_k,
                        )

                    st.markdown(
                        result["answer"]
                    )

                    if result["sources"]:

                        chat_sources(
                            result["sources"],
                            expanded=True,
                        )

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

    page_header(
        "Document Intelligence",
        "Turn document data into measurable insights.",
    )

    if not indexed:

        st.info(
            "Upload and index a PDF from the sidebar to start an analysis.",
            icon=":material/upload_file:",
        )

    analysis_question = st.text_input(
        "Describe the dataset you want to analyze",
        placeholder=(
            "Calculate entropy and information gain "
            "for the PlayTennis dataset"
        ),
        disabled=not indexed,
    )

    run_analysis = st.button(
        "Run Information Gain Analysis",
        type="primary",
        icon=":material/play_arrow:",
        disabled=(
            not indexed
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
                    workspace_id=workspace_id,
                    top_k=top_k,
                )

            analysis = result["analysis"]

            st.html(
                '<div class="dm-section">Analysis Results</div>'
            )

            kpi_cards(analysis)

            gain_chart(
                analysis["information_gain"],
                analysis["target"],
            )

            # --------------------------------------------------
            # INFORMATION GAIN TABLE
            # --------------------------------------------------

            with st.expander(
                "View information gain as a table"
            ):

                st.dataframe(
                    [
                        {
                            "Attribute": name,
                            "Information Gain": round(value, 4),
                        }
                        for name, value
                        in analysis["information_gain"].items()
                    ],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Information Gain": (
                            st.column_config.NumberColumn(
                                format="%.4f"
                            )
                        )
                    },
                )

            # --------------------------------------------------
            # CLASS DISTRIBUTION
            # --------------------------------------------------

            class_chart(
                analysis["class_counts"]
            )

            # --------------------------------------------------
            # EXTRACTED DATASET
            # --------------------------------------------------

            st.html(
                '<div class="dm-section">Extracted Dataset</div>'
            )

            st.dataframe(
                result["records_used"],
                width="stretch",
                height=min(
                    35 * (
                        len(result["records_used"]) + 1
                    ) + 3,
                    640,
                ),
                hide_index=True,
            )

            # --------------------------------------------------
            # RETRIEVED EVIDENCE
            # --------------------------------------------------

            st.html(
                '<div class="dm-section">Retrieved Evidence</div>'
            )

            for source in result["sources"]:

                # Backslash-escape so a filename is not read as Markdown.

                filename = "".join(
                    f"\\{char}"
                    if char in "\\`*_[]:$~<>"
                    else char
                    for char in str(source["filename"])
                )

                with st.expander(
                    f"{filename}, page {source['page']} "
                    f"(distance {source['score']:.4f})",
                    icon=":material/description:",
                ):

                    st.html(
                        source_card(source)
                    )

            st.success(
                "Calculations completed using the Python "
                "information-gain engine.",
                icon=":material/check_circle:",
            )

        except Exception as exc:

            st.error(
                f"Analysis failed: {exc}"
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.html(
    '<div class="dm-footer">'
    "DocuMind | PDF Retrieval · Gemini · "
    "Hugging Face · FAISS · Python"
    "</div>"
)