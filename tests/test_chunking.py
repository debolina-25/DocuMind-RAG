from langchain_core.documents import Document
from app.rag.ingestion import split_documents

def test_split_documents_preserves_source_and_page():
    pages = [Document(
        page_content=("This is a sentence about machine learning. " * 100),
        metadata={"source": "sample.pdf", "page": 3},
    )]
    chunks = split_documents(pages)
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "sample.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 3 for chunk in chunks)
    assert all("chunk_id" in chunk.metadata for chunk in chunks)
