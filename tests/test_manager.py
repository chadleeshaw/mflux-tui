"""The manager screen, driven in a headless app."""

import asyncio

from samples import CIVITAI

from mflux_tui import catalog, gallery, lora_search, manager, tui

ENTRY = catalog.Entry("flux2-klein-4b", "mflux-generate-flux2", "u", {"8": {"repo": "o/r", "size": 4 * 2**30}},
                      downloads=9, updated="2026-01-01")


def open_manager(tmp_path, monkeypatch, check):
    """Push a Manager for ENTRY onto a headless app, wait for its searches, then check(screen)."""
    monkeypatch.setattr(lora_search, "get_json", lambda url: CIVITAI)
    monkeypatch.setattr(manager, "LORAS", tmp_path / "loras")
    monkeypatch.setattr(manager, "OUTPUT", tmp_path)
    monkeypatch.setattr(gallery, "OUTPUT", tmp_path)  # the app's own gallery

    async def scenario():
        app = tui.MfluxTUI()
        app.catalog = [ENTRY]
        async with app.run_test(size=(160, 50)) as pilot:
            screen = manager.Manager(ENTRY.key, [ENTRY])
            await app.push_screen(screen)
            await pilot.pause(0.5)
            check(screen)

    asyncio.run(scenario())


def test_manager_lists_lora_search_results(tmp_path, monkeypatch):
    def check(screen):
        results = screen.query_one("#results")
        assert [results.get_row_at(i)[1] for i in range(results.row_count)] == ["Good"]

    open_manager(tmp_path, monkeypatch, check)


def test_manager_lists_models_from_the_catalog(tmp_path, monkeypatch):
    def check(screen):
        models = screen.query_one("#models-table")
        assert models.get_row_at(0)[:4] == ["flux2-klein-4b", "fastest", "9", "2026-01-01"]

    open_manager(tmp_path, monkeypatch, check)


def test_manager_chooses_the_highlighted_models_repo(tmp_path, monkeypatch):
    def check(screen):
        assert screen.chosen_repo() == "o/r"

    open_manager(tmp_path, monkeypatch, check)
