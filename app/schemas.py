from pydantic import BaseModel, Field

class IndexResponse(BaseModel):
    indexed_files: list[str]
    pages_extracted: int
    chunks_created: int
    message: str

class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=10)

class Source(BaseModel):
    filename: str
    page: int
    chunk_id: str
    score: float | None = None
    text: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    question: str
