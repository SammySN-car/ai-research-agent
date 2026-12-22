"""FastAPI REST API for the AI Research Agent."""

import time
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app import config
from app.agent.graph import get_agent
from app.config import UPLOAD_DIR
from app.db.operations import (
    delete_document,
    get_document,
    list_documents,
    list_queries,
    save_query,
)
from app.rag.ingestion import ingest_document


app = FastAPI(
    title="AI Research Agent",
    description="Upload documents and ask research questions powered by RAG + LangGraph.",
    version="1.0.0",
)

ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="The research question to answer")
    thread_id: str | None = Field(default=None, max_length=128, description="Optional conversation thread ID for memory")


class AnswerResponse(BaseModel):
    answer: str
    sources: list[dict]
    tools_used: list[str]
    latency_ms: int


class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    chunk_count: int


@app.get("/")
def root():
    """Health check endpoint."""
    return {"message": "AI Research Agent API", "status": "running"}


@app.get("/health")
def health():
    """Report whether the external services the API depends on are configured."""
    checks = {
        "llm_configured": bool(config.OPENROUTER_API_KEY),
        "database_configured": bool(config.SUPABASE_URL and config.SUPABASE_KEY),
    }
    return {"status": "ok" if all(checks.values()) else "degraded", "checks": checks}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a document (PDF, TXT, or MD) for ingestion."""
    # Strip any client-supplied directories so "../x" cannot escape UPLOAD_DIR.
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_SUFFIXES}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds the {config.MAX_UPLOAD_MB:g} MB upload limit")

    file_path = UPLOAD_DIR / filename
    file_path.write_bytes(content)

    try:
        doc = ingest_document(str(file_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return UploadResponse(
        message="Document uploaded and ingested successfully",
        document_id=doc["id"],
        filename=doc["filename"],
        chunk_count=doc["chunk_count"],
    )


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """Ask a research question. The agent retrieves context, uses tools, and answers."""
    start = time.time()
    agent = get_agent()
    thread_id = request.thread_id or "default"
    run_config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    result = agent.invoke({
        "messages": [HumanMessage(content=request.question)],
        "context": "",
        "sources": [],
        "tools_used": [],
    }, config=run_config)

    latency_ms = int((time.time() - start) * 1000)
    answer = result["messages"][-1].content
    sources = result.get("sources", [])
    tools_used = result.get("tools_used", [])

    save_query(
        question=request.question,
        answer=answer,
        sources=sources,
        tools_used=tools_used,
        latency_ms=latency_ms,
    )

    return AnswerResponse(
        answer=answer,
        sources=sources,
        tools_used=tools_used,
        latency_ms=latency_ms,
    )


@app.get("/documents")
def get_documents(
    limit: int | None = Query(default=None, ge=1, le=100, description="Page size; omit to return all"),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=200, description="Case-insensitive filename filter"),
):
    """List uploaded documents, newest first."""
    return {"documents": list_documents(limit=limit, offset=offset, search=search)}


@app.get("/documents/{doc_id}")
def get_document_by_id(doc_id: UUID):
    """Fetch a single document record."""
    doc = get_document(str(doc_id))
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: UUID):
    """Delete a document and all its chunks."""
    try:
        deleted = delete_document(str(doc_id))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Delete failed: {e}")
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": "Document deleted successfully"}


@app.get("/queries")
def get_queries(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Return the query history logged by /ask, newest first."""
    return {"queries": list_queries(limit=limit, offset=offset)}
