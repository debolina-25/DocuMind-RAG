from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.config import UPLOAD_DIR, settings
from app.schemas import ChatRequest, ChatResponse, IndexResponse
from app.rag.pipeline import build_index, answer_question

app = FastAPI(
    title="DocuMind — Document Intelligence API",
    description="PDF ingestion, semantic retrieval, and grounded RAG answers with citations.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "service": "DocuMind API"}

@app.post("/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    saved = []
    for file in files:
        if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
        safe_name = Path(file.filename).name
        destination = UPLOAD_DIR / safe_name
        content = await file.read()
        if len(content) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"{safe_name} exceeds the upload size limit.")
        if not content.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail=f"{safe_name} is not a valid PDF file.")
        destination.write_bytes(content)
        saved.append(safe_name)
    return {"uploaded_files": saved, "count": len(saved)}

@app.post("/documents/index", response_model=IndexResponse)
def index_documents():
    pdfs = sorted(UPLOAD_DIR.glob("*.pdf"))
    if not pdfs:
        raise HTTPException(status_code=400, detail="Upload at least one PDF first.")
    try:
        stats = build_index(pdfs)
        return IndexResponse(**stats, message="Documents successfully indexed.")
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/documents")
def list_documents():
    return {"documents": [p.name for p in sorted(UPLOAD_DIR.glob("*.pdf"))]}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        result = answer_question(request.question, request.top_k)
        return ChatResponse(question=request.question, **result)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {exc}") from exc

@app.delete("/documents")
def clear_documents():
    from app.rag import pipeline
    for path in UPLOAD_DIR.glob("*.pdf"):
        path.unlink(missing_ok=True)
    for path in pipeline.INDEX_DIR.glob("*"):
        if path.is_file():
            path.unlink(missing_ok=True)
    pipeline._vector_store = None
    return {"message": "Uploaded PDFs and vector index cleared."}
