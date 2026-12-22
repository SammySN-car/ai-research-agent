"""Document ingestion pipeline: parse → chunk → embed → store."""

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.db.operations import create_chunks, create_document, delete_document
from app.rag.embeddings import get_embedding_engine


def parse_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""
    pdf_reader = PdfReader(file_path)
    pages = [page.extract_text() or "" for page in pdf_reader.pages]
    return "\n".join(pages)


def parse_file(file_path: str) -> str:
    """Parse a file based on its extension."""
    path = Path(file_path)
    extension = path.suffix.lower()
    if extension == ".pdf":
        return parse_pdf(file_path)
    elif extension in {".txt", ".md"}:
        # utf-8-sig drops a leading BOM; undecodable bytes (e.g. a cp1252 file)
        # become U+FFFD instead of failing the whole upload.
        return path.read_text(encoding="utf-8-sig", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {extension}")


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    return text_splitter.split_text(text)


def ingest_document(file_path: str, filename: str | None = None) -> dict:
    """Full ingestion pipeline: parse → chunk → embed → store.

    ``filename`` is the name recorded for the document; it defaults to the
    file's own name. Raises ValueError for unsupported or text-less files.
    """
    path = Path(file_path)
    name = filename or path.name
    text = parse_file(file_path)
    chunks = [c for c in chunk_text(text) if c.strip()]
    if not chunks:
        raise ValueError(f"No extractable text in {name} (scanned/image-only PDF or blank file?)")
    embeddings = get_embedding_engine().embed_batch(chunks)

    doc = create_document(
        filename=name,
        file_type=path.suffix.lstrip("."),
        file_size=path.stat().st_size,
        chunk_count=len(chunks),
    )

    chunk_records = [
        {
            "chunk_index": i,
            "content": content,
            "embedding": embedding,
            "metadata": {"source": name},
        }
        for i, (content, embedding) in enumerate(zip(chunks, embeddings, strict=True))
    ]
    try:
        create_chunks(doc["id"], chunk_records)
    except Exception:
        # Without this the documents row survives with a chunk_count but no
        # searchable chunks, and list_all_documents reports it as ingested.
        delete_document(doc["id"])
        raise

    return doc
