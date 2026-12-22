"""EmbeddingEngine construction with a fake sentence-transformers model (no download)."""

import sys
from types import SimpleNamespace

import pytest

from app.rag import embeddings


def _install_fake_model(monkeypatch, dim):
    class FakeModel:
        def __init__(self, name, device):
            self.name, self.device = name, device

        def get_embedding_dimension(self):
            return dim

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel))


def test_engine_rejects_model_with_wrong_dimension(monkeypatch):
    _install_fake_model(monkeypatch, 768)
    with pytest.raises(ValueError, match="768-dim"):
        embeddings.EmbeddingEngine()


def test_engine_accepts_matching_dimension(monkeypatch):
    _install_fake_model(monkeypatch, embeddings.EMBEDDING_DIM)
    engine = embeddings.EmbeddingEngine()
    assert engine.dim == embeddings.EMBEDDING_DIM
    assert engine.device == "cpu"

