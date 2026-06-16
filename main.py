"""
main.py
FastAPI backend for the Smart Document Assistant RAG pipeline.
Author: Shruti Agarwal

Endpoints:
  POST /upload         – Upload & ingest a document
  POST /query          – Ask a question against indexed documents
  DELETE /reset        – Clear conversation memory
  GET  /health         – Health check
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.rag_pipeline import RAGPipeline

# ── App setup ──────────────────────────────────────────────────
app = FastAPI(
    title="Smart Document Assistant API",
    description=(
        "A production-ready RAG pipeline API that enables semantic Q&A over uploaded documents. "
        "Built with LangChain, OpenAI GPT-4o, ChromaDB, and FastAPI."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Globals ────────────────────────────────────────────────────
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
LLM_MODEL   = os.getenv("LLM_MODEL", "gpt-4o")
STORE_TYPE  = os.getenv("VECTOR_STORE", "chroma")

pipeline: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    global pipeline
    if pipeline is None:
        pipeline = RAGPipeline(
            store_type=STORE_TYPE,
            persist_dir=PERSIST_DIR,
            llm_model=LLM_MODEL,
        )
        # Auto-load existing store if it exists
        if Path(PERSIST_DIR).exists():
            try:
                pipeline.load()
            except Exception:
                pass  # Fresh start if load fails
    return pipeline


# ── Request / Response models ──────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, example="What is the main topic of this document?")

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    model: str

class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    message: str

class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
    store_type: str
    llm_model: str


# ── Endpoints ──────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health and pipeline status."""
    p = get_pipeline()
    return HealthResponse(
        status="ok",
        pipeline_ready=p.chain is not None,
        store_type=STORE_TYPE,
        llm_model=LLM_MODEL,
    )


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document (PDF/DOCX/TXT/MD) and index it into the vector store.
    Supports incremental uploads – each new file is added to the existing index.
    """
    allowed_types = {".pdf", ".docx", ".txt", ".md"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed_types}",
        )

    # Save upload to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        p = get_pipeline()
        # Track vector count before
        before = 0
        try:
            if p.store_manager.vectorstore:
                before = p.store_manager.vectorstore._collection.count() if STORE_TYPE == "chroma" else 0
        except Exception:
            pass

        p.ingest(tmp_path)

        after = 0
        try:
            if p.store_manager.vectorstore:
                after = p.store_manager.vectorstore._collection.count() if STORE_TYPE == "chroma" else 0
        except Exception:
            pass

        return UploadResponse(
            filename=file.filename,
            chunks_indexed=max(after - before, 1),
            message=f"✅ '{file.filename}' ingested successfully. Ask questions via /query.",
        )
    finally:
        os.unlink(tmp_path)


@app.post("/query", response_model=QueryResponse, tags=["Q&A"])
async def query_documents(request: QueryRequest):
    """
    Ask a question against indexed documents.
    Returns a cited answer and source file names.
    Maintains multi-turn conversation history per session.
    """
    p = get_pipeline()
    if p.chain is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload a document first via /upload.",
        )

    result = p.query(request.question)
    answer = result.get("answer", "No answer generated.")

    # Extract unique source file names
    sources = list({
        doc.metadata.get("source_file", doc.metadata.get("source", "Unknown"))
        for doc in result.get("source_documents", [])
    })

    return QueryResponse(answer=answer, sources=sources, model=LLM_MODEL)


@app.delete("/reset", tags=["System"])
async def reset_memory():
    """Clear the conversation memory (start a fresh conversation)."""
    p = get_pipeline()
    p.reset_memory()
    return {"message": "✅ Conversation memory cleared."}


@app.delete("/index", tags=["Documents"])
async def clear_index():
    """⚠️ Delete the entire vector index (irreversible)."""
    global pipeline
    if Path(PERSIST_DIR).exists():
        shutil.rmtree(PERSIST_DIR)
    pipeline = None
    return {"message": "✅ Vector index cleared. Upload new documents to start fresh."}
