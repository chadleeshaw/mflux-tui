"""Run: uv run --with 'textual>=0.87' --with 'textual-image[textual]>=0.8' --with pillow --with pytest pytest tests"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def no_update_check(monkeypatch):
    """Booting the app checks PyPI and runs mflux's python; tests opt in to that."""
    import tui
    monkeypatch.setattr(tui, "mflux_update", lambda: None)
