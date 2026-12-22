"""Widgets shared by the main screen and the manager."""

from textual import on
from textual.binding import Binding
from textual.app import ComposeResult
from textual.containers import Grid
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Select, TextArea
from textual.widgets._select import SelectOverlay


MAX_LIST_ROWS = 10  # the CSS caps the list at 12 rows, 2 of them border
LIST_BORDER_ROWS = 2
LIST_STARTS_BELOW = 2  # by default the list opens this many rows under the current value


class UpSelect(Select):
    """A Select whose list always opens upward, for pickers in bottom rows. Textual's
    `constrain: inflect` only flips when the list doesn't fit below, which short
    lists usually do."""

    def _watch_expanded(self, expanded: bool) -> None:
        super()._watch_expanded(expanded)
        overlay = self.query_one(SelectOverlay)
        if not expanded:
            overlay.styles.offset = (0, 0)
            return
        # The list isn't laid out yet, so work out its height: one row per option.
        # Shift it up from its default spot so it ends at our top.
        height = min(len(self._options), MAX_LIST_ROWS) + LIST_BORDER_ROWS
        overlay.styles.offset = (0, -(height + LIST_STARTS_BELOW))


class PromptArea(TextArea):
    """A TextArea with the Mac editing keys: Cmd+arrows, Option+arrows and Cmd+A. Only terminals
    that report the Cmd (super) key send the Cmd ones; ctrl+a/ctrl+e and F7 work everywhere."""

    BINDINGS = [
        Binding("super+left", "cursor_line_start", show=False),
        Binding("super+right", "cursor_line_end", show=False),
        Binding("super+shift+left", "cursor_line_start(True)", show=False),
        Binding("super+shift+right", "cursor_line_end(True)", show=False),
        Binding("super+up", "document_start", show=False),
        Binding("super+down", "document_end", show=False),
        Binding("alt+left", "cursor_word_left", show=False),
        Binding("alt+right", "cursor_word_right", show=False),
        Binding("alt+shift+left", "cursor_word_left(True)", show=False),
        Binding("alt+shift+right", "cursor_word_right(True)", show=False),
        Binding("super+a", "select_all", show=False),
    ]

    def action_document_start(self) -> None:
        self.move_cursor((0, 0))

    def action_document_end(self) -> None:
        self.move_cursor(self.document.end)


class Confirm(ModalScreen[bool]):
    CSS = """
    Confirm { align: center middle; }
    #dialog { grid-size: 2; grid-gutter: 1 2; padding: 1 2; width: 64; height: auto;
              border: thick $error; background: $surface; }
    #question { column-span: 2; width: 1fr; }
    #dialog Button { width: 1fr; }
    """
    BINDINGS = [("escape", "dismiss(False)", "Cancel"), ("y", "dismiss(True)", "Delete")]

    def __init__(self, question: str) -> None:
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Grid(id="dialog"):
            yield Label(self.question, id="question", markup=False)
            yield Button("Delete (y)", variant="error", id="yes")
            yield Button("Cancel (esc)", id="no")

    def on_mount(self) -> None:
        self.query_one("#no").focus()

    @on(Button.Pressed)
    def answer(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")
