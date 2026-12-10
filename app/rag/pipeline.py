from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from app.config import settings, INDEX_DIR
from app.rag.ingestion import extract_pdf_pages, split_documents
from app.rag.llm import get_llm, SYSTEM_PROMPT

_vector_store: FAISS | None = None
_embeddings: HuggingFaceEmbeddings | None = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings

def build_index(pdf_paths: list[Path]) -> dict:
    global _vector_store
    all_pages: list[Document] = []
    for path in pdf_paths:
        all_pages.extend(extract_pdf_pages(path))
    if not all_pages:
        raise ValueError("No extractable text found. The PDFs may be scanned; OCR is not included yet.")
    chunks = split_documents(all_pages)
    _vector_store = FAISS.from_documents(chunks, get_embeddings())
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _vector_store.save_local(str(INDEX_DIR))
    return {
        "indexed_files": sorted({d.metadata["source"] for d in all_pages}),
        "pages_extracted": len(all_pages),
        "chunks_created": len(chunks),
    }

def load_index():
    global _vector_store
    if _vector_store is None and (INDEX_DIR / "index.faiss").exists():
        _vector_store = FAISS.load_local(
            str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
        )
    return _vector_store

def retrieve(question: str, top_k: int = 4):
    store = load_index()
    if store is None:
        raise ValueError("No index found. Upload PDFs and index documents first.")
    return store.similarity_search_with_score(question, k=top_k)

def answer_question(question: str, top_k: int = 4) -> dict:
    results = retrieve(question, top_k)
    if not results:
        return {"answer": "I could not find relevant passages in the indexed documents.", "sources": []}
    context_parts = []
    sources = []
    for doc, score in results:
        filename = doc.metadata.get("source", "Unknown")
        page = int(doc.metadata.get("page", 0))
        context_parts.append(f"[SOURCE: {filename}, PAGE: {page}]\n{doc.page_content}")
        sources.append({
            "filename": filename,
            "page": page,
            "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            "score": float(score),
            "text": doc.page_content,
        })
    prompt = (
        f"Question: {question}\n\n"
        f"Retrieved document context:\n\n{'\n\n'.join(context_parts)}\n\n"
        "Write an answer grounded only in this context. Include inline citations."
    )
    response = get_llm().invoke([
        ("system", SYSTEM_PROMPT),
        ("human", prompt),
    ])
    return {"answer": response.content, "sources": sources}
