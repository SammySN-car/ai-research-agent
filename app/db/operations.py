"""Database CRUD operations."""

from app.db.client import get_supabase_client
from typing import Any, cast

def create_document(
    filename: str, file_type: str, file_size: int, chunk_count: int
) -> dict:
    """Insert a new document record and return it."""
    client = get_supabase_client()
    data = {
        "filename": filename,
        "file_type": file_type,
        "file_size": file_size,
        "chunk_count": chunk_count,
    }
    response = client.table("documents").insert(data).execute()
    return cast(dict[str, Any], response.data[0])

def create_chunks(document_id: str, chunk_records: list[dict]) -> None:
    """Insert chunk records for a document."""
    client = get_supabase_client()
    rows = [
        {
            "document_id": document_id,
            "chunk_index": record["chunk_index"],
            "content": record["content"],
            "embedding": record["embedding"],
            "metadata": record.get("metadata", {}),
        }
        for record in chunk_records
    ]
    client.table("chunks").insert(rows).execute()

def search_chunks(
    query_embedding: list[float],
    top_k: int = 5,
    threshold: float = 0.3,
) -> list[dict]:
    """Search for similar chunks using the match_documents RPC function."""
    client = get_supabase_client()
    response = client.rpc(
        "match_documents",
        {
            "query_embedding": query_embedding,
            "match_count": top_k,
            "match_threshold": threshold,
        },
    ).execute()
    return cast(list[dict], response.data)

def list_documents(
    limit: int | None = None, offset: int = 0, search: str | None = None,
) -> list[dict]:
    """List documents, newest first, optionally filtered by filename substring and paginated."""
    client = get_supabase_client()
    query = client.table("documents").select("*").order("created_at", desc=True)
    if search:
        # Escape LIKE wildcards so a search for "_" or "%" is literal, not match-all.
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        query = query.ilike("filename", f"%{escaped}%")
    if limit is not None:
        query = query.range(offset, offset + limit - 1)
    response = query.execute()
    return cast(list[dict], response.data)

def get_document(doc_id: str) -> dict | None:
    """Return a single document record, or None if it does not exist."""
    client = get_supabase_client()
    response = client.table("documents").select("*").eq("id", doc_id).limit(1).execute()
    return cast(dict[str, Any], response.data[0]) if response.data else None

def delete_document(doc_id: str) -> bool:
    """Delete a document and its chunks (cascading). Returns False if nothing matched."""
    client = get_supabase_client()
    response = client.table("documents").delete().eq("id", doc_id).execute()
    return bool(response.data)

def save_query(
    question: str, answer: str, sources: list[dict], tools_used: list[str], latency_ms: int,
) -> dict:
    """Log a query and its response."""
    client = get_supabase_client()
    result = client.table("queries").insert({
        "question": question,
        "answer": answer,
        "sources": sources,
        "tools_used": tools_used,
        "latency_ms": latency_ms,
    }).execute()
    return cast(dict[str, Any], result.data[0])

def list_queries(limit: int = 20, offset: int = 0) -> list[dict]:
    """Return logged queries, newest first."""
    client = get_supabase_client()
    response = (
        client.table("queries")
        .select("*")
        .order("created_at", desc=True)
        .range(offset, offset + limit - 1)
        .execute()
    )
    return cast(list[dict], response.data)
