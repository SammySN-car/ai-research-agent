"""Ingestion pipeline tests with the embedding model and Supabase mocked."""

from unittest.mock import MagicMock

import pytest

import app.rag.ingestion as ing


@pytest.fixture
def mocked(monkeypatch):
    engine = MagicMock()
    engine.embed_batch.side_effect = lambda texts: [[0.0] * 384 for _ in texts]
    monkeypatch.setattr(ing, "get_embedding_engine", lambda: engine)
    db = MagicMock()
    db.create_document.return_value = {"id": "doc-1", "filename": "x", "chunk_count": 1}
    monkeypatch.setattr(ing, "create_document", db.create_document)
    monkeypatch.setattr(ing, "create_chunks", db.create_chunks)
    monkeypatch.setattr(ing, "delete_document", db.delete_document)
    return db


def test_blank_file_is_rejected_without_creating_a_document(mocked, tmp_path):
    f = tmp_path / "blank.txt"
    f.write_text("   \n\n  ")
    with pytest.raises(ValueError, match="No extractable text"):
        ing.ingest_document(str(f))
    mocked.create_document.assert_not_called()


def test_chunk_insert_failure_removes_the_document_row(mocked, tmp_path):
    f = tmp_path / "a.md"
    f.write_text("# Title\n\nSome content.")
    mocked.create_chunks.side_effect = RuntimeError("db down")
    with pytest.raises(RuntimeError, match="db down"):
        ing.ingest_document(str(f))
    mocked.delete_document.assert_called_once_with("doc-1")


def test_non_utf8_and_bom_text_files_parse(tmp_path):
    cp1252 = tmp_path / "legacy.txt"
    cp1252.write_bytes("caf\xe9 r\xe9sum\xe9".encode("cp1252"))
    assert ing.parse_file(str(cp1252)).startswith("caf")

    bom = tmp_path / "bom.txt"
    bom.write_bytes("\ufeffhello".encode("utf-8"))
    assert ing.parse_file(str(bom)) == "hello"


def test_filename_override_is_recorded(mocked, tmp_path):
    f = tmp_path / "tmp123.txt"
    f.write_text("real content here")
    ing.ingest_document(str(f), filename="paper.txt")
    assert mocked.create_document.call_args.kwargs["filename"] == "paper.txt"
    records = mocked.create_chunks.call_args.args[1]
    assert records[0]["metadata"] == {"source": "paper.txt"}
