"""LangChain RAG chain — retrieval + LLM answer generation."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.config import OPENROUTER_API_KEY
from app.llm import build_llm
from app.rag.retrieval import retrieve_and_format

RAG_SYSTEM_PROMPT = """\
You are a research assistant. Answer the user's question based ONLY on the \
provided context. If the context doesn't contain enough information, say so \
honestly. Always cite your sources using [Source N] notation.

Context:
{context}"""


def create_rag_chain():
    """Create a RAG chain that retrieves context and generates an answer."""
    if OPENROUTER_API_KEY is None:
        raise ValueError("OPENROUTER_API_KEY must be configured")

    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    return prompt | build_llm() | StrOutputParser()


def rag_chain(question: str) -> dict:
    """Answer a question using the RAG pipeline."""
    context, sources = retrieve_and_format(question)
    chain = create_rag_chain()
    answer = chain.invoke({"context": context, "question": question})
    return {
        "answer": answer,
        "sources": sources,
        "context": context,
    }
