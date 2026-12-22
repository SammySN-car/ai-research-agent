"""Embedding engine using sentence-transformers."""

import numpy as np

from app.config import EMBEDDING_DIM, EMBEDDING_MODEL


class EmbeddingEngine:
    """Generates text embeddings using a local sentence-transformer model."""

    def __init__(self):
        # Imported here so tests can substitute a fake model without loading torch.
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=self.device)
        # Renamed in sentence-transformers 6; requirements still allow 3.x.
        get_dim = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension
        )
        model_dim = get_dim()
        if model_dim != EMBEDDING_DIM:
            raise ValueError(
                f"EMBEDDING_MODEL {EMBEDDING_MODEL!r} produces {model_dim}-dim vectors, but the "
                f"chunks.embedding column is VECTOR({EMBEDDING_DIM}); pick a {EMBEDDING_DIM}-dim "
                "model or migrate the schema"
            )
        self.dim = EMBEDDING_DIM

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string into a normalized vector."""
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def embed_batch(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        """Embed a batch of text strings into normalized vectors."""
        embeddings = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True
        )
        return embeddings.tolist()

    def similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two normalized vectors (dot product)."""
        return float(np.dot(a, b))


_engine: EmbeddingEngine | None = None


def get_embedding_engine() -> EmbeddingEngine:
    """Return a cached EmbeddingEngine instance (loads model once)."""
    global _engine
    if _engine is None:
        _engine = EmbeddingEngine()
    return _engine
