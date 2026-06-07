"""Configuração pytest. Marca 'slow' para testes de latência longos."""
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: marca testes que rodam o pipeline por vários segundos (pytest -m 'not slow' para pular)",
    )
