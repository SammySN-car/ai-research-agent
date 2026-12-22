"""DB operation and agent-tool tests with a mocked Supabase client (no network)."""

from unittest.mock import MagicMock

import pytest

import app.db.operations as ops
from app.agent.graph import retrieve_node


@pytest.fixture
def fake_client(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(ops, "get_supabase_client", lambda: client)
    return client


def _query(client):
    """The fluent query builder: every chained call returns the same mock."""
    q = MagicMock()
    for name in ("select", "order", "ilike", "range", "eq", "limit", "delete"):
        getattr(q, name).return_value = q
    client.table.return_value = q
    return q


def test_list_documents_default_returns_all_newest_first(fake_client):
    q = _query(fake_client)
    q.execute.return_value.data = [{"id": "1"}]
    assert ops.list_documents() == [{"id": "1"}]
    q.order.assert_called_once_with("created_at", desc=True)
    q.range.assert_not_called()
    q.ilike.assert_not_called()


def test_list_documents_paginates_and_filters(fake_client):
    q = _query(fake_client)
    q.execute.return_value.data = []
    ops.list_documents(limit=10, offset=20, search="paper")
    q.ilike.assert_called_once_with("filename", "%paper%")
    q.range.assert_called_once_with(20, 29)


def test_get_document(fake_client):
    q = _query(fake_client)
    q.execute.return_value.data = [{"id": "1"}]
    assert ops.get_document("1") == {"id": "1"}
    q.execute.return_value.data = []
    assert ops.get_document("2") is None


def test_delete_document_reports_whether_rows_matched(fake_client):
    q = _query(fake_client)
    q.execute.return_value.data = [{"id": "1"}]
    assert ops.delete_document("1") is True
    q.execute.return_value.data = []
    assert ops.delete_document("1") is False


def test_list_queries(fake_client):
    q = _query(fake_client)
    q.execute.return_value.data = [{"question": "q"}]
    assert ops.list_queries(limit=5, offset=5) == [{"question": "q"}]
    fake_client.table.assert_called_with("queries")
    q.range.assert_called_once_with(5, 9)


def test_retrieve_node_exposes_sources(monkeypatch):
    import app.agent.graph as graph

    sources = [{"content": "c", "metadata": {"source": "a"}, "similarity": 0.5}]
    monkeypatch.setattr(graph, "retrieve_and_format", lambda q: ("ctx", sources))
    state = {"messages": [MagicMock(content="q")], "context": "", "sources": [], "tools_used": []}
    assert retrieve_node(state) == {"context": "ctx", "sources": sources}


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("round(3.14159, 2)", "3.14"),
        ("sum([1, 2, 3])", "6"),
        ("-2 ** 3", "-8"),
        ("1024 / 8", "128.0"),
        ("max(1, 7) % 4", "3"),
    ],
)
def test_calculate_supported_expressions(expr, expected):
    from app.agent.tools import calculate

    assert calculate.invoke({"expression": expr}) == expected


@pytest.mark.parametrize(
    "expr",
    [
        "().__class__.__bases__[0].__subclasses__()",
        "__import__('os').system('echo hi')",
        "9 ** 9 ** 9",
        "pow(10, 100000)",
        "'a' * 10",
    ],
)
def test_calculate_rejects_unsafe_expressions(expr):
    from app.agent.tools import calculate

    assert calculate.invoke({"expression": expr}).startswith("Calculation error")


def test_tool_node_reports_unknown_and_failing_tools_instead_of_raising(monkeypatch):
    import app.agent.graph as graph

    broken = MagicMock()
    broken.invoke.side_effect = RuntimeError("supabase timeout")
    monkeypatch.setitem(graph._TOOLS_BY_NAME, "search_docs", broken)
    last = MagicMock(tool_calls=[
        {"name": "web_search", "args": {}, "id": "a"},
        {"name": "search_docs", "args": {"query": "q"}, "id": "b"},
        {"name": "calculate", "args": {"expression": "6 * 7"}, "id": "c"},
    ])
    out = graph.tool_node({"messages": [last]})["messages"]
    assert [m.tool_call_id for m in out] == ["a", "b", "c"]
    assert "unknown tool 'web_search'" in out[0].content
    assert "supabase timeout" in out[1].content
    assert out[2].content == "42"


def test_list_documents_search_treats_like_wildcards_literally(fake_client):
    q = _query(fake_client)
    q.execute.return_value.data = []
    ops.list_documents(search="100%_v2")
    q.ilike.assert_called_once_with("filename", "%100\\%\\_v2%")


def test_format_context_tolerates_null_metadata_and_similarity():
    from app.rag.retrieval import format_context

    out = format_context([{"content": "body", "metadata": None, "similarity": None}])
    assert "[Source 1 — unknown] (similarity: 0.00)" in out
