"""Environment-variable parsing."""

import pytest

from app.config import _env_number


def test_blank_env_var_uses_default(monkeypatch):
    monkeypatch.setenv("TOP_K", "  ")
    assert _env_number("TOP_K", 5, int) == 5


def test_valid_env_var_is_cast(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "0.7")
    assert _env_number("TEMPERATURE", 0.1) == 0.7


def test_invalid_env_var_names_the_variable(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "500 chars")
    with pytest.raises(ValueError, match="CHUNK_SIZE='500 chars'"):
        _env_number("CHUNK_SIZE", 500, int)
