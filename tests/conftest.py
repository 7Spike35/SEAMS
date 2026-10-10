"""Offline tests never depend on a developer's credentials or endpoints."""
import pytest

@pytest.fixture(autouse=True)
def local_test_environment(monkeypatch):
    for key, value in {
        'LLM_MODEL': 'test-model', 'LLM_API_KEY': 'EMPTY',
        'LLM_BASE_URL': 'http://127.0.0.1:8000/v1',
        'ACTOR_BASE_URL': 'http://sandbox-host:8000/v1',
        'TB21_DATASET': '/path/to/test-dataset',
    }.items():
        monkeypatch.setenv(key, value)
