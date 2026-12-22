"""Where the project keeps its folders."""

from pathlib import Path

import common


def test_env_path_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("MFLUX_TUI_X", raising=False)
    assert common.env_path("MFLUX_TUI_X", Path("/default")) == Path("/default")


def test_env_path_expands_home_and_resolves(monkeypatch):
    monkeypatch.setenv("MFLUX_TUI_X", "~/gallery")
    assert common.env_path("MFLUX_TUI_X", Path("/default")) == Path.home().resolve() / "gallery"


def test_env_path_ignores_an_empty_value(monkeypatch):
    monkeypatch.setenv("MFLUX_TUI_X", "")
    assert common.env_path("MFLUX_TUI_X", Path("/default")) == Path("/default")


def test_ensure_dirs_creates_all_three(tmp_path, monkeypatch):
    for name in ("MODELS_DIR", "OUTPUT", "LORAS"):
        monkeypatch.setattr(common, name, tmp_path / "deep" / name.lower())
    common.ensure_dirs()
    common.ensure_dirs()  # again: already there is fine
    assert all((tmp_path / "deep" / name).is_dir() for name in ("models_dir", "output", "loras"))
