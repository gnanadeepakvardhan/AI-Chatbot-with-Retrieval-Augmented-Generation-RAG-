"""
RAG Chatbot - FastAPI Backend
Author: AI Engineer Portfolio Project
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import os
import time
import logging

from rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Chatbot API",
    description="Context-aware chatbot using Retrieval-Augmented Generation",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static frontend
app.mount("/static", StaticFiles(directory="../frontend/static"), name="static")

# Initialize RAG pipeline
rag = RAGPipeline()

# ──────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"
    top_k: Optional[int] = 5

class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]
    session_id: str
    latency_ms: float
    tokens_used: int

class IndexRequest(BaseModel):
    texts: List[str]
    metadata: Optional[List[dict]] = None

class IndexResponse(BaseModel):
    indexed: int
    total_documents: int
    message: str

class StatsResponse(BaseModel):
    total_documents: int
    index_size_mb: float
    embedding_model: str
    llm_model: str
    uptime_seconds: float

# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

START_TIME = time.time()

@app.get("/")
async def serve_frontend():
    return FileResponse("../frontend/index.html")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "uptime": time.time() - START_TIME}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main chat endpoint — retrieves context and generates answer."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        t0 = time.time()
        result = rag.query(
            question=request.message,
            session_id=request.session_id,
            top_k=request.top_k,
        )
        latency = (time.time() - t0) * 1000

        return ChatResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=request.session_id,
            latency_ms=round(latency, 2),
            tokens_used=result.get("tokens_used", 0),
        )
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/index", response_model=IndexResponse)
async def index_documents(request: IndexRequest):
    """Add documents to the FAISS vector store."""
    try:
        count = rag.add_documents(request.texts, request.metadata)
        return IndexResponse(
            indexed=count,
            total_documents=rag.get_document_count(),
            message=f"Successfully indexed {count} documents",
        )
    except Exception as e:
        logger.error(f"Indexing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload and index a text or PDF file."""
    try:
        content = await file.read()
        text = content.decode("utf-8", errors="ignore")
        chunks = rag.chunk_text(text)
        count = rag.add_documents(chunks, [{"source": file.filename}] * len(chunks))
        return {"filename": file.filename, "chunks_indexed": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/session/{session_id}")
async def clear_session(session_id: str):
    """Clear conversation history for a session."""
    rag.clear_session(session_id)
    return {"message": f"Session {session_id} cleared"}


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """Return system stats."""
    return StatsResponse(
        total_documents=rag.get_document_count(),
        index_size_mb=rag.get_index_size_mb(),
        embedding_model=rag.embedding_model_name,
        llm_model=rag.llm_model_name,
        uptime_seconds=round(time.time() - START_TIME, 1),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
