# DocuMind — Document Intelligence & RAG

A portfolio-ready Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents, ask questions in natural language, and receive grounded answers with page-level source citations.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![RAG](https://img.shields.io/badge/AI-RAG-purple)
![License](https://img.shields.io/badge/License-MIT-green)

## What it does

- Upload one or more PDFs.
- Extract text while retaining page numbers.
- Split documents into overlapping chunks.
- Create semantic embeddings with a Hugging Face Sentence-Transformers model.
- Store and retrieve vectors using FAISS.
- Generate answers with an OpenAI-compatible LLM API.
- Return citations containing the source filename and page number.
- Inspect retrieved passages and similarity scores.
- Evaluate retrieval with Recall@K / Hit Rate@K and answer quality with a small groundedness checklist.
- Use a FastAPI backend and Streamlit interface.

> **Important:** The embedding model runs locally. Answer generation requires an API key for an OpenAI-compatible provider. No API key is included in this repository.

## Architecture

```mermaid
flowchart TD
    A[PDF Upload] --> B[PyMuPDF text extraction]
    B --> C[Page-aware text chunks]
    C --> D[Hugging Face embeddings]
    D --> E[FAISS vector index]
    Q[User question] --> R[Question embedding]
    R --> E
    E --> F[Top-k relevant chunks]
    F --> G[LLM with grounded prompt]
    G --> H[Answer + page citations]
    F --> I[Retrieved evidence panel]
```

## Free public demo deployment (recommended)

For a free public demo, deploy the Streamlit app directly on Streamlit Community Cloud. In this mode, Streamlit runs PDF ingestion, Hugging Face embeddings, FAISS retrieval, and OpenAI answer generation in one process. The FastAPI service remains available for local/API use.

1. Push this repository to GitHub.
2. Sign in at https://share.streamlit.io/ using the GitHub account that can access this repository.
3. Select **Create app** and choose repository `debolina-25/DocuMind-RAG`, branch `main`, and file path `frontend/streamlit_app.py`.
4. In **Advanced settings → Secrets**, add:

   ```toml
   LLM_API_KEY = "your_openai_api_key"
   LLM_MODEL = "gpt-4o-mini"
   ```

5. Deploy. The first start downloads the embedding model and may take several minutes.

**Free-tier limitations:** uploaded PDFs and the FAISS index use temporary local storage and may disappear when the app restarts or is redeployed. Do not upload confidential documents. Community Cloud has resource limits; if the app exceeds them, reduce document size/chunk count or choose a paid host.

**OpenAI billing is separate from ChatGPT.** Configure API billing/credits in the OpenAI Platform before expecting answer generation to work. Never commit the API key to GitHub.

## Quick start

### 1. Requirements

- Python 3.10 or newer
- An LLM API key from an OpenAI-compatible provider
- Git

### 2. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/documind-rag.git
cd documind-rag

python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

### 3. Configure the LLM

Edit `.env`:

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

For another OpenAI-compatible provider, set its base URL, model name, and API key according to that provider's documentation.

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

Open the interactive API docs at http://127.0.0.1:8000/docs.

### 5. Run the user interface

In another terminal:

```bash
streamlit run frontend/streamlit_app.py
```

The UI opens in your browser. Upload PDFs, click **Index documents**, then ask questions.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| POST | `/documents/upload` | Upload PDF files |
| POST | `/documents/index` | Chunk, embed and index uploaded PDFs |
| POST | `/chat` | Ask a question and receive citations |
| GET | `/documents` | List indexed source documents |
| DELETE | `/documents` | Clear the current local index |

Example chat request:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the main topic of the document?","top_k":4}'
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_API_KEY` | empty | API key for answer generation |
| `LLM_BASE_URL` | OpenAI URL | OpenAI-compatible API base URL |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` | `900` | Chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `DEFAULT_TOP_K` | `4` | Number of retrieved chunks |
| `DATA_DIR` | `data` | Local storage directory |

## Evaluation

Run the included retrieval evaluation after indexing your own PDFs:

```bash
python -m evaluation.evaluate_retrieval \
  --questions evaluation/sample_questions.json \
  --k 4
```

The sample file is a template. Replace its questions and expected source filenames with questions grounded in the PDFs you indexed. The script reports Hit Rate@K and Recall@K based on source-document matches. This is a retrieval proxy, not a complete measure of answer correctness.

For answer-quality evaluation, use `evaluation/answer_review_template.csv` to manually score:
- **Faithfulness:** Is every factual claim supported by retrieved evidence?
- **Relevance:** Does the answer address the question?
- **Citation accuracy:** Do the cited pages actually support the claim?
- **Completeness:** Does the answer cover the important parts?

## Repository structure

```text
documind-rag/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── schemas.py
│   └── rag/
│       ├── __init__.py
│       ├── ingestion.py
│       ├── llm.py
│       └── pipeline.py
├── frontend/
│   └── streamlit_app.py
├── evaluation/
│   ├── __init__.py
│   ├── evaluate_retrieval.py
│   ├── sample_questions.json
│   └── answer_review_template.csv
├── tests/
│   ├── test_chunking.py
│   └── test_prompt.py
├── data/
│   ├── uploads/.gitkeep
│   └── index/.gitkeep
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EVALUATION.md
│   └── screenshots/README.md
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── LICENSE
└── requirements.txt
```

## Design decisions

1. **Page-aware extraction:** Each PDF page is extracted separately so citations can point to page numbers.
2. **Local embeddings:** Sentence-Transformers avoids sending document text to an embedding API.
3. **FAISS:** Efficient similarity search for a compact local portfolio project.
4. **Grounded generation:** The system instructs the LLM to use only retrieved context and say when the evidence is insufficient.
5. **Transparent retrieval:** The API returns source chunks and scores so the retrieval stage can be inspected.

## Current limitations

- The initial implementation uses a single local FAISS index for the running application; it is intended for a personal/demo deployment, not multi-tenant production.
- The index is rebuilt when the Index documents button is used.
- PDFs with scanned images need OCR; this version extracts embedded text and does not perform OCR.
- Similarity scores are not calibrated probabilities.
- The answer model may still make mistakes. Always verify citations against the original PDF.

## Roadmap

- [ ] OCR for scanned PDFs
- [ ] Per-user document collections and authentication
- [ ] Persistent document metadata database
- [ ] Reranking with a cross-encoder
- [ ] Streaming responses
- [ ] Automated faithfulness evaluation
- [ ] Cloud deployment and monitoring

## Screenshots

Add genuine screenshots of your running app to `docs/screenshots/` and embed them here. Do not use mock screenshots as evidence of a working implementation.

## License

MIT. See [LICENSE](LICENSE).
