"""Agent tools — functions the LLM can invoke during reasoning."""

import ast
import operator

from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.db.operations import list_documents
from app.llm import build_llm
from app.rag.retrieval import format_context, retrieve_context


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow}
# Caps exponent size so the LLM cannot hang the worker with e.g. 9**9**9.
_MAX_EXPONENT = 10_000


def _eval_math(node: ast.AST):
    """Evaluate an arithmetic AST without eval(); anything else is rejected.

    eval() with empty __builtins__ is escapable through attribute access
    (e.g. ().__class__.__subclasses__()), so only literals, arithmetic, and
    a fixed set of functions are allowed.
    """
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_math(e) for e in node.elts]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_math(node.left), _eval_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        args = [_eval_math(a) for a in node.args]
        if node.func.id == "pow" and len(args) >= 2 and abs(args[1]) > _MAX_EXPONENT:
            raise ValueError("exponent too large")
        return _FUNCS[node.func.id](*args)
    raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")


@tool
def search_docs(query: str) -> str:
    """Search uploaded documents for content relevant to the query.

    Use this tool when the user asks a question that might be answered
    by the uploaded research documents.
    """
    results = retrieve_context(query, top_k=5)
    if not results:
        return "No relevant documents found."
    return format_context(results)


@tool
def summarize_text(text: str) -> str:
    """Summarize a long piece of text into a concise overview.

    Use this tool when the retrieved context is too long or when
    the user explicitly asks for a summary.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize the following text concisely. "
                   "Preserve key facts and findings."),
        ("human", "{text}"),
    ])
    chain = prompt | build_llm() | StrOutputParser()
    return chain.invoke({"text": text})


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Use this tool for any arithmetic or numerical computation.
    Examples: '25 * 4 + 10', '1024 / 8', 'round(3.14159, 2)'.
    """
    try:
        return str(_eval_math(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Calculation error: {e}"


@tool
def list_all_documents() -> str:
    """List all uploaded documents with their chunk counts.

    Use this tool when the user wants to know what documents
    are available in the knowledge base.
    """
    docs = list_documents()
    if not docs:
        return "No documents uploaded yet."
    lines = [
        f"- {d['filename']} ({d['chunk_count']} chunks, {d['file_type']})"
        for d in docs
    ]
    return "\n".join(lines)


TOOLS = [search_docs, summarize_text, calculate, list_all_documents]
