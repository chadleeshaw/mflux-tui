"""UpSelect leans on Textual internals: fail here, not in the UI, when an upgrade moves them."""

import asyncio

import pytest
from textual.app import App
from textual.widgets import Select
from textual.widgets._select import SelectOverlay

from mflux_tui import widgets


def test_upselect_relies_on_textual_internals_that_exist():
    assert hasattr(Select, "_watch_expanded")
    assert hasattr(widgets.UpSelect([("a", 1)]), "_options")
    assert SelectOverlay


def edit(keys, text="one two\nthree four"):
    """Type `keys` into a PromptArea holding `text` (cursor at the end) and return the area."""
    class Host(App):
        def compose(self):
            yield widgets.PromptArea(text, id="p")

    async def run():
        async with Host().run_test() as pilot:
            area = pilot.app.query_one("#p")
            area.focus()
            area.move_cursor(area.document.end)
            await pilot.press(*keys)
            return area.cursor_location, area.selected_text

    return asyncio.run(run())


@pytest.mark.parametrize("keys,cursor", [
    (["super+left"], (1, 0)), (["home"], (1, 0)), (["ctrl+a"], (1, 0)),
    (["super+left", "super+right"], (1, 10)), (["ctrl+e"], (1, 10)),
    (["super+up"], (0, 0)), (["super+up", "super+down"], (1, 10)),
    (["alt+left"], (1, 6)), (["alt+left", "alt+left", "alt+right"], (1, 5)),
])
def test_prompt_area_cursor_keys(keys, cursor):
    assert edit(keys)[0] == cursor


def test_prompt_area_select_all_and_line_selection():
    assert edit(["super+a"])[1] == "one two\nthree four"
    assert edit(["super+shift+left"])[1] == "three four"
    assert edit(["alt+shift+left"])[1] == "four"
