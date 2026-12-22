"""Central configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env")


def _env_number(name: str, default: float, cast: type = float):
    """Read a numeric env var; blank means default, garbage names the variable."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return cast(default)
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"Environment variable {name}={raw!r} is not a valid {cast.__name__}") from None


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = 384

CHUNK_SIZE = _env_number("CHUNK_SIZE", 500, int)
CHUNK_OVERLAP = _env_number("CHUNK_OVERLAP", 50, int)

TOP_K = _env_number("TOP_K", 5, int)
SIMILARITY_THRESHOLD = _env_number("SIMILARITY_THRESHOLD", 0.3)

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
TEMPERATURE = _env_number("TEMPERATURE", 0.1)

MAX_UPLOAD_MB = _env_number("MAX_UPLOAD_MB", 20)
