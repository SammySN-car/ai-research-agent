"""Shared OpenRouter chat model factory."""

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.config import (
    LLM_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    TEMPERATURE,
)


def build_llm() -> ChatOpenAI:
    """Return a ChatOpenAI client pointed at OpenRouter."""
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        api_key=SecretStr(OPENROUTER_API_KEY) if OPENROUTER_API_KEY is not None else None,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "AI Research Agent",
        },
    )
