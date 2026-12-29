import pytest


@pytest.fixture(autouse=True)
def temp_usage_file(tmp_path, monkeypatch):
    """Never write to the real data/usage.json during tests."""
    monkeypatch.setattr("ai_engineering.usage.USAGE_FILE", tmp_path / "usage.json")
