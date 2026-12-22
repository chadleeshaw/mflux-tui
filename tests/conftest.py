"""Run: uv run --with pytest pytest"""

import pytest


@pytest.fixture(autouse=True)
def isolated_from_the_network_and_home(monkeypatch, tmp_path):
    """Booting the app reads the model catalog and checks GitHub for a newer release; tests opt in to the real thing."""
    from mflux_tui import catalog, tui
    monkeypatch.setattr(catalog, "CACHE", tmp_path / "catalog.json")
    monkeypatch.setattr(tui, "cached", lambda: ([], True))
    monkeypatch.setattr(tui, "app_update", lambda: None)
