"""The app: its helpers and tests that boot it headless."""

import asyncio

from mflux_tui import catalog, gallery, manager, tui


def test_progress_label_fills_done_part():
    label = tui.progress_label(3, 8, 20)
    assert label.plain == "3/8".center(20)
    assert [(s.start, s.end) for s in label.spans if "2e7d32" in str(s.style)] == [(0, 8)]
    assert tui.progress_label(0, 0, 10).plain == "0/0".center(10)  # no divide by zero


def test_pluralize():
    assert [tui.pluralize(n, "download") for n in (1, 2)] == ["1 download", "2 downloads"]


def boot(tmp_path, monkeypatch, scenario):
    """Run scenario(app, pilot) in a headless app with a catalog of just the default model."""
    out = tmp_path / "output"
    (out / "trips").mkdir(parents=True)
    monkeypatch.setattr(gallery, "OUTPUT", out)
    monkeypatch.setattr(tui, "cached", lambda: ([catalog.DEFAULT_ENTRY], True))
    monkeypatch.setattr(tui, "is_downloaded", lambda repo: True)

    async def run():
        app = tui.MfluxTUI()
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(run())


def test_app_lists_downloaded_model_and_gallery_folders(tmp_path, monkeypatch):
    async def scenario(app, pilot):
        assert app.model_entry() is catalog.DEFAULT_ENTRY
        assert [item.kind for item in app.query_one("#gallery").children] == ["folder"]

    boot(tmp_path, monkeypatch, scenario)


def test_generate_passes_the_controls_to_gen_sh(tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(tui.MfluxTUI, "generate", lambda self, args: launched.append(args))

    async def scenario(app, pilot):
        app.query_one("#prompt").text = "a cat"
        app.query_one("#steps").value = "4"
        app.query_one("#seed").value = "7"
        app.action_generate()

    boot(tmp_path, monkeypatch, scenario)
    entry = catalog.DEFAULT_ENTRY
    assert launched == [["a cat", "-c", entry.command, "-r", entry.quants["8"]["repo"], "-b", entry.key,
                         "-w", "1024", "-h", "1024", "-t", "4", "-s", "7"]]


def test_f2_opens_manager_and_escape_closes_it(tmp_path, monkeypatch):
    async def scenario(app, pilot):
        await pilot.press("f2")
        await pilot.pause()
        assert isinstance(app.screen, manager.Manager)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, manager.Manager)

    boot(tmp_path, monkeypatch, scenario)


def test_gallery_creates_renames_and_deletes_a_folder(tmp_path, monkeypatch):
    async def scenario(app, pilot):
        gallery_widget = app.query_one("#gallery")
        gallery_widget.focus()
        for key, text in (("n", "dogs"), ("r", "cats")):
            if key == "r":
                gallery_widget.index = [c.path.name for c in gallery_widget.children].index("dogs")
            await pilot.press(key)
            await pilot.pause()
            await pilot.press(*text, "enter")
            await pilot.pause(0.3)
        names = sorted(c.path.name for c in gallery_widget.children)
        assert names == ["cats", "trips"]
        gallery_widget.index = [c.path.name for c in gallery_widget.children].index("cats")
        await pilot.press("d")
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause(0.3)
        assert sorted(c.path.name for c in gallery_widget.children) == ["trips"]

    boot(tmp_path, monkeypatch, scenario)


def test_double_click_opens_a_folder_like_enter(tmp_path, monkeypatch):
    async def scenario(app, pilot):
        gallery_widget = app.query_one("#gallery")
        await pilot.click("#gallery", offset=(3, 1))
        await pilot.pause(0.2)
        assert gallery_widget.cwd == tmp_path / "output"  # one click only highlights
        await pilot.click("#gallery", offset=(3, 1), times=2)
        await pilot.pause(0.3)
        assert gallery_widget.cwd == tmp_path / "output" / "trips"

    boot(tmp_path, monkeypatch, scenario)


def test_command_palette_offers_to_update_the_app(tmp_path, monkeypatch):
    async def scenario(app, pilot):
        assert "Update mflux-tui" in [c.title for c in app.get_system_commands(app.screen)]

    boot(tmp_path, monkeypatch, scenario)


def test_footer_shows_the_command_palette_key(tmp_path, monkeypatch):
    async def scenario(app, pilot):
        assert app.query_one("Footer").show_command_palette

    boot(tmp_path, monkeypatch, scenario)


def test_command_palette_has_no_screenshot_command(tmp_path, monkeypatch):
    async def scenario(app, pilot):
        titles = [c.title for c in app.get_system_commands(app.screen)]
        assert "Screenshot" not in titles and "Quit" in titles

    boot(tmp_path, monkeypatch, scenario)


def test_app_announces_a_newer_release_of_itself(tmp_path, monkeypatch):
    from mflux_tui import selfupdate
    monkeypatch.setattr(tui, "app_update", lambda: selfupdate.AppUpdate("0.1.0", "0.2.0", "url"))

    async def scenario(app, pilot):
        await pilot.pause(0.3)
        assert any("mflux-tui 0.2.0 is out" in n.message for n in app._notifications)

    boot(tmp_path, monkeypatch, scenario)


def test_palette_update_from_a_checkout_says_to_git_pull(tmp_path, monkeypatch):
    monkeypatch.setattr(tui, "installed_version", lambda: None)

    async def scenario(app, pilot):
        commands = {c.title: c for c in app.get_system_commands(app.screen)}
        commands["Update mflux-tui"].callback()
        await pilot.pause(0.3)
        assert any("git pull" in n.message for n in app._notifications)

    boot(tmp_path, monkeypatch, scenario)
