import pytest


@pytest.fixture(autouse=True)
def _isolated_usage_settings(tmp_path, monkeypatch):
    """Never read or write the real usage-count settings, and never send counts, while testing."""
    monkeypatch.setenv("YAPTAX_CONFIG_DIR", str(tmp_path / "yaptax-config"))
