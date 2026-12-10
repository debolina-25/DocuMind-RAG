# Architecture notes

## Request lifecycle

1. The client uploads PDF files to `POST /documents/upload`.
2. The API validates extension, PDF signature, and maximum file size.
3. `POST /documents/index` extracts each page with PyMuPDF.
4. Recursive character splitting creates overlapping chunks while preserving source and page metadata.
5. Hugging Face Sentence-Transformers creates normalized embeddings locally.
6. FAISS stores vectors for similarity retrieval.
7. `/chat` retrieves top-k chunks and passes only those chunks to the configured chat model.
8. The response contains generated text plus retrieved evidence metadata.

## Why these components?

- **PyMuPDF:** fast PDF text extraction and page-level provenance.
- **Sentence-Transformers:** portable local semantic embeddings.
- **FAISS:** lightweight local vector search.
- **LangChain:** document abstraction, splitting, vector-store and model integrations.
- **FastAPI:** typed API contracts and interactive OpenAPI docs.
- **Streamlit:** quick interactive demo UI.

## Trust and security considerations

- Never commit `.env` or API credentials.
- Treat uploaded documents as untrusted input. The prompt explicitly rejects instructions found inside documents and uses the documents as evidence only.
- This demo has no authentication, rate limiting, malware scanning, or tenant isolation. Do not expose it publicly with sensitive documents.
- `allow_dangerous_deserialization=True` is used only to load the locally generated FAISS index. Do not load index files from untrusted sources.
