"""API tests. Supabase, the embedding model, and the LLM agent are all mocked."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import app.api.main as api

DOC_ID = "3f2b8c1e-1d2a-4c3b-9e8f-0a1b2c3d4e5f"


@pytest.fixture
def client():
    return TestClient(api.app)


def test_health_reports_config(client, monkeypatch):
    monkeypatch.setattr(api.config, "OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(api.config, "SUPABASE_URL", "u")
    monkeypatch.setattr(api.config, "SUPABASE_KEY", "k")
    assert client.get("/health").json() == {
        "status": "ok",
        "checks": {"llm_configured": True, "database_configured": True},
    }

    monkeypatch.setattr(api.config, "SUPABASE_KEY", None)
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["checks"]["database_configured"] is False


def test_root_unchanged(client):
    assert client.get("/").json() == {"message": "AI Research Agent API", "status": "running"}


def test_upload_strips_path_traversal(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    seen = {}

    def fake_ingest(path, filename):
        p = Path(path)
        seen.update(path=p, filename=filename, content=p.read_bytes())
        return {"id": DOC_ID, "filename": filename, "chunk_count": 1}

    monkeypatch.setattr(api, "ingest_document", fake_ingest)
    res = client.post("/upload", files={"file": ("../../evil.txt", b"hello", "text/plain")})
    assert res.status_code == 200
    assert seen["filename"] == "evil.txt"
    assert seen["path"].name == "evil.txt"
    assert seen["path"].parent.parent == tmp_path
    assert seen["content"] == b"hello"


def test_upload_stages_each_request_separately_and_cleans_up(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    paths = []

    def fake_ingest(path, filename):
        paths.append(path)
        return {"id": DOC_ID, "filename": filename, "chunk_count": 1}

    monkeypatch.setattr(api, "ingest_document", fake_ingest)
    for body in (b"first", b"second"):
        assert client.post("/upload", files={"file": ("paper.txt", body)}).status_code == 200
    assert paths[0] != paths[1]
    assert list(tmp_path.iterdir()) == []


def test_upload_unusable_file_is_400_and_staging_removed(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api, "ingest_document", MagicMock(side_effect=ValueError("No extractable text")))
    res = client.post("/upload", files={"file": ("scan.pdf", b"%PDF-1.4")})
    assert res.status_code == 400
    assert "No extractable text" in res.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_upload_rejects_bad_type_empty_and_oversize(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api, "ingest_document", MagicMock())
    monkeypatch.setattr(api.config, "MAX_UPLOAD_MB", 0.001)

    assert client.post("/upload", files={"file": ("a.exe", b"x")}).status_code == 400
    assert client.post("/upload", files={"file": ("a.txt", b"")}).status_code == 400
    res = client.post("/upload", files={"file": ("a.txt", b"x" * 2048)})
    assert res.status_code == 413
    api.ingest_document.assert_not_called()


def test_upload_ingestion_failure_is_500(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api, "ingest_document", MagicMock(side_effect=RuntimeError("boom")))
    res = client.post("/upload", files={"file": ("a.md", b"# hi")})
    assert res.status_code == 500
    assert "boom" in res.json()["detail"]


def test_ask_returns_sources_and_logs_them(client, monkeypatch):
    sources = [{"id": "c1", "content": "text", "metadata": {"source": "a.pdf"}, "similarity": 0.9}]
    agent = MagicMock()
    agent.invoke.return_value = {
        "messages": [SimpleNamespace(content="the answer")],
        "sources": sources,
        "tools_used": ["search_docs"],
    }
    monkeypatch.setattr(api, "get_agent", lambda: agent)
    save = MagicMock()
    monkeypatch.setattr(api, "save_query", save)

    res = client.post("/ask", json={"question": "what?", "thread_id": "t1"})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "the answer"
    assert body["sources"] == sources
    assert body["tools_used"] == ["search_docs"]
    assert save.call_args.kwargs["sources"] == sources
    assert agent.invoke.call_args.kwargs["config"] == {"configurable": {"thread_id": "t1"}}
    assert body["thread_id"] == "t1"


def _stub_agent(monkeypatch):
    agent = MagicMock()
    agent.invoke.return_value = {"messages": [SimpleNamespace(content="a")], "sources": [], "tools_used": []}
    monkeypatch.setattr(api, "get_agent", lambda: agent)
    return agent


def test_ask_without_thread_id_gets_a_fresh_thread_each_time(client, monkeypatch):
    agent = _stub_agent(monkeypatch)
    monkeypatch.setattr(api, "save_query", MagicMock())
    first = client.post("/ask", json={"question": "q1"}).json()["thread_id"]
    second = client.post("/ask", json={"question": "q2"}).json()["thread_id"]
    assert first and second and first != second
    used = [c.kwargs["config"]["configurable"]["thread_id"] for c in agent.invoke.call_args_list]
    assert used == [first, second]


def test_ask_still_answers_when_query_logging_fails(client, monkeypatch):
    _stub_agent(monkeypatch)
    monkeypatch.setattr(api, "save_query", MagicMock(side_effect=RuntimeError("db down")))
    res = client.post("/ask", json={"question": "q"})
    assert res.status_code == 200
    assert res.json()["answer"] == "a"


def test_ask_validates_question_length(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 4001}).status_code == 422


def test_list_documents_passes_pagination_and_search(client, monkeypatch):
    lister = MagicMock(return_value=[{"id": DOC_ID}])
    monkeypatch.setattr(api, "list_documents", lister)

    assert client.get("/documents").json() == {"documents": [{"id": DOC_ID}]}
    lister.assert_called_with(limit=None, offset=0, search=None)

    client.get("/documents?limit=10&offset=20&search=paper")
    lister.assert_called_with(limit=10, offset=20, search="paper")

    assert client.get("/documents?limit=0").status_code == 422
    assert client.get("/documents?limit=101").status_code == 422
    assert client.get("/documents?offset=-1").status_code == 422


def test_get_document_by_id(client, monkeypatch):
    monkeypatch.setattr(api, "get_document", lambda doc_id: {"id": doc_id} if doc_id == DOC_ID else None)
    assert client.get(f"/documents/{DOC_ID}").json() == {"id": DOC_ID}
    assert client.get("/documents/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/documents/not-a-uuid").status_code == 422


def test_delete_document(client, monkeypatch):
    monkeypatch.setattr(api, "delete_document", lambda doc_id: doc_id == DOC_ID)
    res = client.delete(f"/documents/{DOC_ID}")
    assert res.status_code == 200
    assert res.json() == {"message": "Document deleted successfully"}
    assert client.delete("/documents/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.delete("/documents/not-a-uuid").status_code == 422


def test_list_queries(client, monkeypatch):
    lister = MagicMock(return_value=[{"question": "q"}])
    monkeypatch.setattr(api, "list_queries", lister)
    assert client.get("/queries?limit=5&offset=10").json() == {"queries": [{"question": "q"}]}
    lister.assert_called_with(limit=5, offset=10)
    assert client.get("/queries?limit=500").status_code == 422
