"""F2 manager screen: download/delete base models, search and install LoRAs."""

import asyncio
from pathlib import Path
from typing import NamedTuple

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import (
    Button, DataTable, Footer, Input, Label, ListItem, ListView, ProgressBar, Select, Switch,
    TabbedContent, TabPane,
)

from .catalog import QUANTS, Entry, build, quant_name, ram_bytes, repo_cache_dir, your_speeds
from .common import LORAS, OUTPUT
from .downloads import (
    DownloadState, disk_size, download_lora, download_model, format_size, remove_cached_repo, sidecar_path,
    stop_download,
)
from .lora_search import (
    FINDERS, SOURCE_NAMES, SORTS, LoraResult, count_column_title, is_trending, ranking_basis,
)
from .widgets import Confirm, UpSelect

NEVER_RUN = 1e9  # sorts models you haven't run yet last
MAX_NAME_CHARS = 50


class ChosenFile(NamedTuple):
    result: LoraResult
    url: str
    dest: Path


def table_name(result: LoraResult) -> str:
    """Long names would push the other columns off screen."""
    name = result.name if len(result.name) <= MAX_NAME_CHARS else result.name[:MAX_NAME_CHARS - 1] + "…"
    return f"{name} 🔞" if result.nsfw else name


def result_row(index: int, result: LoraResult, trending: bool) -> tuple[str, str, str, str]:
    figure = f"{result.rank:,.0f}" if trending else f"{result.downloads:,}"
    return str(index + 1), table_name(result), result.author[:18], figure


def info_text(result: LoraResult) -> Text:
    info = Text.assemble((result.name + "\n", "bold"), f"by {result.author} · {result.source_label}\n",
                         f"{result.page}\n\n")
    if result.trigger:
        info.append("Trigger words\n", "bold")
        info.append(", ".join(result.trigger) + "\n\n")
    if result.description:
        info.append(result.description)
    return info


def entry_speeds(entry: Entry, speeds: dict[str, float]) -> list[float]:
    """Seconds per image for each of the entry's quants you have run."""
    return [speeds[quant["repo"]] for quant in entry.quants.values() if quant["repo"] in speeds]


# Sort name → (key(entry, your speeds), newest/biggest first).
MODEL_SORTS = {
    "Most downloaded (30d)": (lambda entry, speeds: entry.downloads, True),
    "Newest": (lambda entry, speeds: entry.updated, True),
    "Smallest": (lambda entry, speeds: min(q["size"] for q in entry.quants.values()), False),
    "Fastest for you": (lambda entry, speeds: min(entry_speeds(entry, speeds), default=NEVER_RUN), False),
}


def quant_option(entry: Entry, bits: str) -> tuple[str, str]:
    size = entry.quants[bits]["size"]
    label = f"{quant_name(bits)} ≈{format_size(size)}" if size else quant_name(bits)
    return label, bits


class Manager(Screen):
    CSS = """
    /* Same look as the main controls row: 3-row round boxes on the plain background. */
    Manager .bar { height: 3; background: $background; }
    Manager .bar > * { height: 3; margin-right: 1; border: round $primary-darken-2; background: $background; }
    Manager .bar > *:focus, Manager .bar > *:focus-within { border: round $primary; }
    Manager .bar SelectCurrent { border: none; height: 1; padding: 0 1; background: $background; }
    Manager .bar Input { padding: 0 1; }
    Manager .bar Button { min-width: 14; }
    Manager .bar #download-model, Manager .bar #lora-install { border: round $primary; background: $primary; }
    Manager .bar #delete-model { border: round $error; background: $error; }
    Manager .bar ProgressBar { width: 40; border: none; padding: 1 1 0 1; }
    Manager .bar .status { width: 1fr; border: none; padding: 1 1 0 1; color: $text-muted; }
    Manager #nsfw-label { border: none; }
    Manager .bar Switch { border: round $primary-darken-2; }
    #lora-status { height: 1; padding: 0 1; color: $text-muted; }
    #family { width: 40; }
    #source { width: 20; }
    #sort { width: 22; }
    #query { width: 1fr; }
    #nsfw-label { padding: 1 0 0 1; width: auto; }
    /* Fit everything to the window: no screen-level scrollbars. */
    Manager { overflow: hidden; }
    Manager TabbedContent, Manager ContentSwitcher, Manager TabPane { height: 1fr; }
    #lora-body { height: 1fr; }
    #results-col { width: 2fr; }
    #results { height: 1fr; overflow-x: hidden; }
    #side { width: 1fr; min-width: 40; padding: 0 1; }
    #info { width: 1fr; height: 1fr; overflow-y: auto; }
    #file { width: 1fr; }
    #side Button { width: 1fr; margin-top: 1; }
    #installed { height: 8; border: round $primary-darken-2; }
    #models-table { height: 1fr; }
    #model-sort { width: 30; }
    #bits { width: 24; }
    """
    BINDINGS = [("escape", "dismiss", "Close"), ("f2", "dismiss", "Close")]

    def __init__(self, model_key: str, entries: list[Entry]) -> None:
        super().__init__()
        self.model_key = model_key
        self.entries = {entry.key: entry for entry in entries}
        self.results: list[LoraResult] = []
        self.ram = ram_bytes()
        self.speeds: dict[str, float] = {}

    def compose(self) -> ComposeResult:
        with TabbedContent(initial="loras"):
            with TabPane("LoRAs", id="loras"):
                with Horizontal(classes="bar"):
                    yield Select([(key, key) for key in sorted(self.entries)], value=self.model_key,
                                 allow_blank=False, id="family")
                    yield Select([(name, key) for key, name in SOURCE_NAMES.items()], value="civitai",
                                 allow_blank=False, id="source")
                    yield Select([(name, name) for name in SORTS], value="Top this month",
                                 allow_blank=False, id="sort")
                    yield Input(placeholder="search, Enter (empty = most downloaded)", id="query")
                    yield Label("NSFW", id="nsfw-label")
                    yield Switch(False, id="nsfw")
                with Horizontal(id="lora-body"):
                    with Vertical(id="results-col"):
                        yield DataTable(id="results", cursor_type="row", zebra_stripes=True)
                        yield Label("", id="lora-status", markup=False)
                    with Vertical(id="side"):
                        yield Label("", id="info", markup=False)
                        yield Select([], id="file", prompt="file to install")
                        yield Button("Install", id="install", variant="primary")
                        yield ProgressBar(id="lora-progress", show_eta=False)
                        yield ListView(id="installed")
                        yield Button("Remove installed LoRA", id="remove", variant="error")
            with TabPane("Models", id="models"):
                with Horizontal(classes="bar"):
                    yield Select([(name, name) for name in MODEL_SORTS], value=next(iter(MODEL_SORTS)),
                                 allow_blank=False, id="model-sort")
                    yield Button("Refresh list", id="refresh-catalog")
                yield DataTable(id="models-table", cursor_type="row", zebra_stripes=True)
                with Horizontal(classes="bar"):
                    yield UpSelect([], id="bits", prompt="bits")
                    yield Button("Download", id="download-model", variant="primary")
                    yield Button("Delete", id="delete-model", variant="error")
                    yield ProgressBar(id="model-progress", show_eta=False)
                    yield Label("", id="model-status", classes="status", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#models-table", DataTable).add_columns(
            "Model", "Note", "Downloads (30d)", "Updated", f"Best fit ({self.ram // 2**30} GB)", "Size",
            "Your speed", "Downloaded")
        self.query_one("#installed").border_title = "Installed"
        self.load_speeds()
        self.show_progress()
        self.set_interval(1, self.show_progress)
        self.refresh_installed()
        self.search()

    @property
    def family(self) -> str:
        return self.query_one("#family", Select).value

    def status(self, message: str, tab: str = "lora") -> None:
        """Each tab has its own status line, so messages stay next to what they're about."""
        self.query_one(f"#{tab}-status", Label).update(message)

    def running(self, key: str | None) -> DownloadState | None:
        """The download for key (a repo or LoRA path) if it's still going."""
        state = self.app.downloads.get(key)
        return state if state and not state.ended else None

    @on(Select.Changed, "#family")
    @on(Select.Changed, "#source")
    @on(Select.Changed, "#sort")
    @on(Switch.Changed, "#nsfw")
    @on(Input.Submitted, "#query")
    def search_again(self) -> None:
        self.refresh_installed()
        self.search()

    @work(exclusive=True, group="search")
    async def search(self) -> None:
        model = self.entries[self.family]
        source = self.query_one("#source", Select).value
        query = self.query_one("#query", Input).value.strip()
        nsfw = self.query_one("#nsfw", Switch).value
        sort = self.query_one("#sort", Select).value
        self.status(f"Searching {SOURCE_NAMES[source]}…")
        try:
            self.results = await asyncio.to_thread(FINDERS[source], model, query, nsfw, sort)
        except Exception as error:  # network/API errors: report, keep the pane usable
            self.status(f"Search failed: {error}")
            return
        self.show_results(source, sort)
        self.status(f"{len(self.results)} LoRAs for {model.key} · {ranking_basis(source, sort)}")
        if not self.results:
            self.query_one("#info", Label).update("No results.")

    def show_results(self, source: str, sort: str) -> None:
        # The order is the API's ranking for the period, which the counts we get can't
        # always show, so number the rows and show the figure each source ranks by.
        trending = is_trending(source, sort)
        table = self.query_one("#results", DataTable)
        table.clear(columns=True)
        table.add_columns("#", "Name", "By", count_column_title(source, sort))
        for index, result in enumerate(self.results):
            table.add_row(*result_row(index, result, trending), key=str(index))

    def highlighted_result(self) -> LoraResult | None:
        row = self.query_one("#results", DataTable).cursor_row
        if row is None or row >= len(self.results):
            return None
        return self.results[row]

    @on(DataTable.RowHighlighted, "#results")
    def show_result(self) -> None:
        result = self.highlighted_result()
        if result is None:
            return
        self.query_one("#info", Label).update(info_text(result))
        files = self.query_one("#file", Select)
        files.set_options([(name, index) for index, (name, _) in enumerate(result.files)])
        if result.files:
            files.value = 0

    def chosen_file(self) -> ChosenFile | None:
        """The highlighted LoRA, its chosen file's URL, and where it installs to."""
        result, choice = self.highlighted_result(), self.query_one("#file", Select).value
        if result is None or choice is Select.BLANK:
            return None
        filename, url = result.files[choice]
        return ChosenFile(result, url, LORAS / self.family / Path(filename).name)

    @on(Button.Pressed, "#install")
    def install(self) -> None:
        chosen = self.chosen_file()
        if chosen is None:
            self.notify("Pick a LoRA and a file first", severity="warning")
            return
        if state := self.running(str(chosen.dest)):  # the button reads Cancel while it runs
            stop_download(state)
            return
        if chosen.dest.exists():
            self.notify(f"{chosen.dest.name} is already installed")
            return
        # An app worker, not a screen worker: it keeps going after this screen closes.
        self.app.run_worker(download_lora(self.app, chosen.result, chosen.url, chosen.dest),
                            group="downloads", exit_on_error=False)
        self.show_progress()

    def refresh_installed(self) -> None:
        installed = self.query_one("#installed", ListView)
        installed.clear()
        for path in sorted((LORAS / self.family).glob("*.safetensors")):
            item = ListItem(Label(path.stem, markup=False))
            item.lora_path = path
            installed.append(item)

    @on(Button.Pressed, "#remove")
    def remove_lora(self) -> None:  # not remove(): that would shadow Widget.remove
        item = self.query_one("#installed", ListView).highlighted_child
        if item is None:
            self.notify("Pick an installed LoRA first", severity="warning")
            return

        def remove_if_confirmed(confirmed: bool | None) -> None:
            if confirmed:
                item.lora_path.unlink(missing_ok=True)
                sidecar_path(item.lora_path).unlink(missing_ok=True)
                self.refresh_installed()

        self.app.push_screen(Confirm(f"Remove {item.lora_path.name}?"), remove_if_confirmed)

    @work(group="speeds")
    async def load_speeds(self) -> None:
        # Reads every output image's metadata: off the UI thread.
        self.speeds = await asyncio.to_thread(your_speeds, OUTPUT)
        self.refresh_models()

    def entries_in_sort_order(self) -> list[Entry]:
        key, newest_first = MODEL_SORTS[self.query_one("#model-sort", Select).value]
        return sorted(self.entries.values(), key=lambda entry: key(entry, self.speeds), reverse=newest_first)

    def downloaded_labels(self, entry: Entry) -> list[str]:
        """"8-bit (4.2 GB)" for each of the entry's quants that is on disk."""
        labels = []
        for bits, quant in entry.quants.items():
            folder = repo_cache_dir(quant["repo"])
            if folder.exists():
                labels.append(f"{quant_name(bits)} ({format_size(disk_size(folder))})")
        return labels

    def model_row(self, entry: Entry) -> tuple[str, ...]:
        best = entry.suggested(self.ram)
        size = entry.quants[best]["size"] if best else 0
        speeds = entry_speeds(entry, self.speeds)
        return (entry.key, entry.note, f"{entry.downloads:,}", entry.updated,
                quant_name(best) if best else "too big",
                f"≈{format_size(size)}" if size else "?",
                f"{min(speeds):.0f}s" if speeds else "—",
                ", ".join(self.downloaded_labels(entry)))

    @on(Select.Changed, "#model-sort")
    def refresh_models(self) -> None:
        table = self.query_one("#models-table", DataTable)
        current = self.highlighted_entry()
        table.clear()
        for entry in self.entries_in_sort_order():
            table.add_row(*self.model_row(entry), key=entry.key)
        if current is not None:
            table.move_cursor(row=table.get_row_index(current.key))

    def highlighted_entry(self) -> Entry | None:
        table = self.query_one("#models-table", DataTable)
        if not table.row_count:
            return None
        return self.entries[table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value]

    @on(DataTable.RowHighlighted, "#models-table")
    def show_quants(self) -> None:
        entry = self.highlighted_entry()
        if entry is None:
            return
        available = [bits for bits in QUANTS if bits in entry.quants]
        bits = self.query_one("#bits", Select)
        bits.set_options([quant_option(entry, b) for b in available])
        bits.value = entry.suggested(self.ram) or available[-1]

    def chosen_repo(self) -> str | None:
        entry, bits = self.highlighted_entry(), self.query_one("#bits", Select).value
        return entry.quants[bits]["repo"] if entry and bits in entry.quants else None

    def repo_or_warn(self) -> str | None:
        """chosen_repo(), with a toast when nothing is chosen."""
        repo = self.chosen_repo()
        if repo is None:
            self.notify("Pick a model and a bit level first", severity="warning")
        return repo

    @on(Button.Pressed, "#refresh-catalog")
    def refresh_catalog(self) -> None:
        self.rebuild()

    @work(exclusive=True, group="catalog")
    async def rebuild(self) -> None:
        self.status("Refreshing the model list from Hugging Face…", "model")
        try:
            entries = await asyncio.to_thread(build)
        except Exception as error:
            self.status(f"Refresh failed: {error}", "model")
            return
        self.entries = {entry.key: entry for entry in entries}
        self.app.catalog = entries
        self.refresh_models()
        self.status(f"{len(entries)} models", "model")

    @on(Button.Pressed, "#download-model")
    def start_model_download(self) -> None:
        entry, repo = self.highlighted_entry(), self.repo_or_warn()
        if repo is None:
            return
        if state := self.running(repo):  # the button reads Cancel while it runs
            stop_download(state)
            return
        total = next(q["size"] for q in entry.quants.values() if q["repo"] == repo)
        # An app worker, not a screen worker: it keeps going after this screen closes.
        self.app.run_worker(download_model(self.app, repo, total), group="downloads", exit_on_error=False)
        self.show_progress()

    def show_progress(self) -> None:
        """Mirror the newest model and LoRA downloads into each tab's progress bar and status."""
        self.update_action_labels()
        self.show_download_progress("model")
        self.show_download_progress("lora")

    def update_action_labels(self) -> None:
        """Download/Install read Cancel while the highlighted item is downloading."""
        chosen = self.chosen_file()
        installing = chosen is not None and self.running(str(chosen.dest)) is not None
        downloading = self.running(self.chosen_repo()) is not None
        self.query_one("#install", Button).label = "Cancel" if installing else "Install"
        self.query_one("#download-model", Button).label = "Cancel" if downloading else "Download"

    def show_download_progress(self, kind: str) -> None:
        bar = self.query_one(f"#{kind}-progress", ProgressBar)
        active = [d for d in self.app.downloads.values() if d.kind == kind and not d.ended]
        bar.display = bool(active)
        if not active:
            return
        state = active[-1]
        bar.update(total=max(state.total, state.done) or None, progress=state.done)
        more = f" (+{len(active) - 1} more)" if len(active) > 1 else ""
        size = f" of ≈{format_size(state.total)}" if state.total else ""
        self.status(f"Downloading {state.name}: {format_size(state.done)}{size}{more}"
                    " — you can close this screen, it keeps going", kind)

    @on(Button.Pressed, "#delete-model")
    def delete_model(self) -> None:
        repo = self.repo_or_warn()
        if repo is None:
            return
        path = repo_cache_dir(repo)
        if not path.exists():
            self.notify("That bit level isn't downloaded")
            return

        def delete_if_confirmed(confirmed: bool | None) -> None:
            if confirmed:
                remove_cached_repo(path)
                self.refresh_models()
                self.status(f"Deleted {repo}", "model")

        self.app.push_screen(Confirm(f"Delete {repo} ({format_size(disk_size(path))})?"),
                             delete_if_confirmed)
