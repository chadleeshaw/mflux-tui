"""Prompt mflux (via gen.sh) and browse ./output images in the terminal."""

import asyncio
import sys
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Button, Footer, Input, RichLog, Select, TextArea

from .catalog import DEFAULT_ENTRY, QUANTS, Entry, build, cached, ensure_mflux, is_downloaded, quant_name
from .common import LORAS, ensure_dirs
from .downloads import DownloadState, format_size, stop_download, trigger_words
from .gallery import Gallery, GalleryItem
from .generation import Generation, parse_progress
from .manager import Manager
from .preview import Preview
from .selfupdate import app_update, install_update, installed_version
from .widgets import Confirm, PromptArea, UpSelect

NO_LORA = ""
SIZES = {
    "Square 1024×1024": (1024, 1024),
    "Portrait 768×1344": (768, 1344),
    "Landscape 1344×768": (1344, 768),
}
BORDER_TITLES = {
    "#prompt": "Prompt (ctrl+g to generate)",
    "#negative": "Negative prompt (what to leave out)",
    "#seed": "seed",
    "#steps": "steps",
    "#size": "size",
    "#model": "model",
    "#lora": "lora",
    "#lora-scale": "strength",
    "#gallery": "Gallery",
}


def progress_label(step: int, total: int, width: int) -> Text:
    """The Generate button as a progress bar: "3/8" centred, the done part filled in."""
    text = Text(f"{step}/{total}".center(width), style="bold")
    text.stylize("on #2e7d32", 0, round(width * step / max(total, 1)))
    return text


def pluralize(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


class MfluxTUI(App):
    CSS = """
    /* Focus is shown one way everywhere: the box's border brightens, like the controls row. */
    #gallery { width: 34; border: round $primary-darken-2; }
    #gallery:focus { border: round $primary; background-tint: 0%; }
    #gallery Label { text-wrap: nowrap; text-overflow: ellipsis; }
    #preview { border: round $primary; }
    #image { width: 1fr; height: 1fr; }
    #caption { width: 1fr; min-width: 30; height: 1fr; padding: 0 2; overflow-y: auto; }
    /* Dropdown lists: as wide as their longest entry (within reason), one line each. */
    SelectOverlay { width: auto; min-width: 100%; max-width: 64; text-wrap: nowrap; text-overflow: ellipsis; }
    #prompts { height: 6; }
    #prompts TextArea { width: 1fr; height: 6; border: round $primary-darken-2; }
    #prompts TextArea:focus { border: round $primary; }
    #negative { margin-left: 1; }
    /* One look for the whole row: 3-row round boxes, titles in the border. */
    #controls { height: 3; background: $background; }
    #controls > * { height: 3; margin-right: 1; border: round $primary-darken-2;
                    background: $background; }
    #controls > *:focus, #controls > *:focus-within { border: round $primary; }
    /* App-wide, every screen: focused buttons keep their colours (Textual's
       default inverts the label, which looks stuck after a click). */
    Button:focus { text-style: bold; }
    #controls SelectCurrent { border: none; height: 1; padding: 0 1; background: $background; }
    #controls Input { padding: 0 1; }
    #seed { width: 12; }
    #steps { width: 12; }
    #model { width: 2fr; min-width: 20; max-width: 38; }
    #size { width: 1fr; min-width: 16; max-width: 26; }
    #lora { width: 1fr; min-width: 16; max-width: 30; }
    #lora-scale { width: 14; }
    #reroll { min-width: 6; width: 6; }
    #generate { width: 16; min-width: 16; border: round $primary; background: $primary; text-style: bold; }
    #generate.busy { background: $primary-darken-3; }
    /* Two rows, keys on the lower one: balances the terminal's own bottom padding. */
    Footer { height: 2; }
    FooterKey { height: 2; content-align: left bottom; }
    #log { height: 10; border: round $secondary; display: none; }
    #log.shown { display: block; }
    """

    BINDINGS = [
        # priority: the prompt TextArea would otherwise eat these.
        Binding("ctrl+g", "generate", "Generate", priority=True),
        Binding("ctrl+o", "open", "Full size", show=False),
        ("f1", "toggle_keys", "Keys"),
        ("f2", "manager", "Models"),
        Binding("ctrl+e", "manager", show=False),  # no fn key needed on a Mac keyboard
        Binding("escape", "escape", show=False),
        Binding("ctrl+r", "redraw", "Redraw", show=False),
        Binding("ctrl+l", "toggle_log", "Log", show=False),
        Binding("ctrl+q", "quit_safely", "Quit", show=False, priority=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.catalog: list[Entry] = []
        self.by_repo: dict[str, Entry] = {}
        self.downloads: dict[str, DownloadState] = {}  # repo or LoRA path → progress
        self.generation: Generation | None = None
        self.toasted_lora: str | None = None

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield Gallery(id="gallery")
            yield Preview(id="preview")
        with Horizontal(id="prompts"):
            yield PromptArea(id="prompt", soft_wrap=True, highlight_cursor_line=False)
            yield PromptArea(id="negative", soft_wrap=True, highlight_cursor_line=False)
        with Horizontal(id="controls"):
            # Filled by refresh_model_picker() on mount.
            yield UpSelect([("loading…", "")], allow_blank=False, id="model")
            yield Input(placeholder="random", id="seed", type="integer")
            yield Button("🎲", id="reroll", tooltip="Random seed")
            yield Input(placeholder="auto", id="steps", type="integer",
                        tooltip="Empty uses the model's default; the image's details show what ran")
            yield UpSelect([(name, name) for name in SIZES], value=next(iter(SIZES)),
                           allow_blank=False, id="size")
            yield UpSelect([("none", NO_LORA)], value=NO_LORA, allow_blank=False, id="lora")
            yield Input("1.0", id="lora-scale", type="number")
            yield Button("Generate", id="generate", variant="primary")
        yield RichLog(id="log", wrap=True)
        yield Footer()

    async def on_mount(self) -> None:
        for selector, title in BORDER_TITLES.items():
            self.query_one(selector).border_title = title
        self.set_interval(1, self.show_downloads)
        self.catalog, fresh = cached()
        self.refresh_model_picker()
        if not fresh:
            self.rebuild_catalog()
        self.check_app_update()
        await self.query_one(Gallery).load()
        self.query_one("#prompt", TextArea).focus()

    def model_options(self) -> tuple[dict[str, Entry], list[tuple[str, str]]]:
        """Every downloaded quant in the catalog, as (repo → entry, picker options)."""
        by_repo: dict[str, Entry] = {}
        options = []
        for entry in sorted(self.catalog or [DEFAULT_ENTRY], key=lambda e: e.key):
            for bits in QUANTS:
                repo = entry.quants.get(bits, {}).get("repo")
                if repo and (is_downloaded(repo) or entry is DEFAULT_ENTRY):
                    by_repo[repo] = entry
                    options.append((f"{entry.key} · {quant_name(bits)}", repo))
        if not options:  # catalog loaded but nothing downloaded yet
            repo = DEFAULT_ENTRY.quants["8"]["repo"]
            by_repo[repo] = DEFAULT_ENTRY
            options.append((f"{DEFAULT_ENTRY.key} · 8-bit (downloads on first run)", repo))
        return by_repo, options

    def refresh_model_picker(self) -> None:
        """Rebuild the model list, keeping the pick if it's still there, and the LoRAs that go with it."""
        self.by_repo, options = self.model_options()
        picker = self.query_one("#model", Select)
        current = picker.value
        picker.set_options(options)
        picker.value = current if current in self.by_repo else options[0][1]
        self.refresh_lora_picker()

    @work(exclusive=True, group="catalog")
    async def rebuild_catalog(self) -> None:
        # Stale or missing cache: refresh from Hugging Face in the background.
        try:
            self.catalog = await asyncio.to_thread(build)
        except Exception as error:
            self.query_one("#log", RichLog).write(f"model list refresh failed: {error}")
            return
        self.refresh_model_picker()

    def get_system_commands(self, screen):
        """The command palette (ctrl+p): Textual's own commands, minus Screenshot, plus the app's update."""
        yield from (c for c in super().get_system_commands(screen) if c.title != "Screenshot")
        yield SystemCommand("Update mflux-tui", "Install the newest mflux-tui release from GitHub",
                            self.update_app)

    @work(exclusive=True, group="app-update")
    async def check_app_update(self) -> None:
        try:
            update = await asyncio.to_thread(app_update)
        except Exception as error:  # offline, GitHub rate limit: not worth interrupting for
            self.query_one("#log", RichLog).write(f"mflux-tui update check failed: {error}")
            return
        if update:
            self.notify(f"mflux-tui {update.latest} is out (you have {update.installed}).\n"
                        "Install it from the command palette (ctrl+p): Update mflux-tui",
                        title="mflux-tui update", timeout=15)

    @work(exclusive=True, group="app-update")
    async def update_app(self) -> None:
        """Install the newest release; it takes effect after a restart."""
        if installed_version() is None:
            self.notify("Running from a checkout: update it with git pull", title="mflux-tui update")
            return
        try:
            update = await asyncio.to_thread(app_update)
        except Exception as error:
            self.notify(f"Update check failed: {error}", severity="error", title="mflux-tui update")
            return
        if update is None:
            self.notify("mflux-tui is up to date", title="mflux-tui update")
            return
        self.notify(f"Installing mflux-tui {update.latest}…", title="mflux-tui update")
        if error := await install_update(update):
            self.notify(f"Install failed: {error}", severity="error", title="mflux-tui update", timeout=15)
        else:
            self.notify(f"Installed {update.latest}. Quit and start mflux-tui again to use it.",
                        title="mflux-tui update", timeout=15)

    def running_downloads(self) -> list[DownloadState]:
        return [state for state in self.downloads.values() if not state.ended]

    def show_downloads(self) -> None:
        """While a model downloads and nothing is generating, say so in the status line."""
        active = self.running_downloads()
        if active and self.generation is None:
            state = active[-1]
            size = f" of ≈{format_size(state.total)}" if state.total else ""
            self.set_status(f"Downloading {state.name}: {format_size(state.done)}{size}")

    def download_finished(self, key: str) -> None:
        """A model or LoRA download ended: say so and refresh the pickers and the manager."""
        state = self.downloads[key]
        if state.stop:
            self.set_status(f"Cancelled download of {state.name}")
        elif state.error:
            self.notify(f"Download of {state.name} failed: {state.error}", severity="error", timeout=10)
        else:
            self.notify(f"Downloaded {state.name} — it's in the {state.kind} picker")
            self.set_status(f"Downloaded {state.name}")
        self.refresh_model_picker()
        if isinstance(self.screen, Manager):
            self.screen.refresh_models()
            self.screen.refresh_installed()
            self.screen.show_progress()

    def set_status(self, text: str) -> None:
        """Status sits in the prompt box's bottom border, out of the controls row."""
        self.query_one("#prompt").border_subtitle = text

    def model_entry(self) -> Entry:
        return self.by_repo[self.query_one("#model", Select).value]

    def refresh_lora_picker(self, keep: str | None = None) -> None:
        """List loras/<model>/*.safetensors for the selected model; rescanned on every model change.
        `keep` stays selected if it's listed; by default, the current pick."""
        lora = self.query_one("#lora", Select)
        if keep is None:
            keep = lora.value
        files = sorted((LORAS / self.model_entry().key).glob("*.safetensors"))
        lora.set_options([("none", NO_LORA)] + [(f.stem, str(f)) for f in files])
        lora.value = keep if keep in {str(f) for f in files} else NO_LORA

    def action_manager(self) -> None:
        # Downloads, deletes and installs may have changed both pickers.
        self.push_screen(Manager(self.model_entry().key, self.catalog or [DEFAULT_ENTRY]),
                         lambda _: self.refresh_model_picker())

    @on(Select.Changed, "#lora")
    def on_lora_changed(self, event: Select.Changed) -> None:
        """A LoRA's trigger words switch its style on, so they belong in the prompt."""
        if event.value and (words := trigger_words(Path(event.value))):
            text = ", ".join(words)
            self.set_status("Put in prompt: " + text)
            # Reloading the picker (model switch, download) re-fires Changed: toast once per LoRA.
            if event.value != self.toasted_lora:
                self.notify(f"Add these words to your prompt to activate the LoRA:\n{text}",
                            title="LoRA trigger words", timeout=8)
        self.toasted_lora = event.value

    @on(Select.Changed, "#model")
    def on_model_changed(self) -> None:
        # Keep the current pick if it exists for this model (remix sets both at once).
        self.refresh_lora_picker()

    @on(Gallery.Shown)
    def show_in_preview(self, event: Gallery.Shown) -> None:
        preview = self.query_one(Preview)
        if event.item is None:
            preview.show_nothing()
        else:
            preview.show_item(event.item)

    def action_redraw(self) -> None:
        self.screen.refresh(repaint=True)

    def action_open(self) -> None:
        self.query_one(Gallery).action_open()

    @on(Gallery.Remix)
    def remix_from_gallery(self, event: Gallery.Remix) -> None:
        self.remix(event.item)

    def remix(self, item: GalleryItem) -> None:
        meta = item.meta
        if not meta:
            self.notify("No settings stored in this image", severity="warning")
            return
        self.apply_prompt_settings(meta)
        self.apply_model_settings(meta)
        self.query_one("#prompt", TextArea).focus()
        self.set_status("Remixing — tweak the prompt and ctrl+g")

    def apply_prompt_settings(self, meta: dict) -> None:
        self.query_one("#prompt", TextArea).text = meta.get("prompt", "")
        self.query_one("#negative", TextArea).text = meta.get("negative_prompt") or ""
        self.query_one("#seed", Input).value = str(meta.get("seed", ""))
        self.query_one("#steps", Input).value = str(meta.get("steps") or "")
        size = (meta.get("width"), meta.get("height"))
        for name, dims in SIZES.items():
            if dims == size:
                self.query_one("#size", Select).value = name

    def apply_model_settings(self, meta: dict) -> None:
        if meta.get("model_path") in self.by_repo:
            self.query_one("#model", Select).value = meta["model_path"]
        loras = meta.get("lora_paths") or []
        self.refresh_lora_picker(keep=loras[0] if loras else NO_LORA)
        self.query_one("#lora-scale", Input).value = str((meta.get("lora_scales") or [1.0])[0])

    @on(Button.Pressed, "#reroll")
    def reroll(self) -> None:
        self.query_one("#seed", Input).value = ""

    def action_toggle_keys(self) -> None:
        if self.screen.query("HelpPanel"):
            self.action_hide_help_panel()
        else:
            self.action_show_help_panel()

    def action_escape(self) -> None:
        """Esc closes the keys panel, else jumps from the prompt or controls to the gallery."""
        if self.screen.query("HelpPanel"):
            self.action_hide_help_panel()
        else:
            self.query_one("#gallery").focus()

    def action_toggle_log(self) -> None:
        self.query_one("#log").toggle_class("shown")

    @on(Input.Submitted)
    @on(Button.Pressed, "#generate")
    def action_generate(self) -> None:
        if self.generation is not None:  # the button doubles as Cancel while running
            self.generation.cancel()
            return
        prompt = self.query_one("#prompt", TextArea).text.strip()
        if not prompt:
            self.notify("Enter a prompt first", severity="warning")
            return
        self.generate(self.generate_args(prompt))

    def generate_args(self, prompt: str) -> list[str]:
        """gen.sh's arguments for what the controls say."""
        width, height = SIZES[self.query_one("#size", Select).value]
        entry = self.model_entry()
        args = [prompt, "-c", entry.command, "-r", self.query_one("#model", Select).value, "-b", entry.key,
                "-w", str(width), "-h", str(height)]
        if negative := self.query_one("#negative", TextArea).text.strip():
            args += ["-n", negative]
        if steps := self.query_one("#steps", Input).value.strip():
            args += ["-t", steps]
        if seed := self.query_one("#seed", Input).value.strip():
            args += ["-s", seed]
        if lora := self.query_one("#lora", Select).value:
            args += ["-l", lora, "-L", self.query_one("#lora-scale", Input).value.strip() or "1.0"]
        return args

    @work(exclusive=True)
    async def generate(self, args: list[str]) -> None:
        button = self.query_one("#generate", Button)
        button.add_class("busy")
        button.label = "Loading…"
        button.tooltip = "Click or ctrl+g to cancel"
        self.set_status("Loading model…")
        # Text, not markup: prompts may contain [brackets].
        self.query_one("#log", RichLog).write(Text.assemble(("generating: ", "bold"), args[0]))
        # New images land in the folder the gallery is showing.
        run = self.generation = await Generation.start(args, self.query_one(Gallery).cwd)
        try:
            async for frame in run.frames():
                self.show_frame(frame, run)
            await run.proc.wait()
            await self.finish_generation(run)
        finally:  # also on quit, when the worker is cancelled
            if run.running:
                run.cancel()
                await run.proc.wait()
            self.generation = None
            run.cleanup()
            button.remove_class("busy")
            button.label = "Generate"
            button.tooltip = None

    def show_frame(self, frame: str, run: Generation) -> None:
        """A tqdm progress frame updates the status, button and preview; anything else is logged."""
        progress = parse_progress(frame)
        if progress is None:
            self.query_one("#log", RichLog).write(frame)
            return
        eta = "" if progress.left is None else f" · {progress.left} left"
        self.set_status(f"Generating {progress.step}/{progress.total}{eta}")
        button = self.query_one("#generate", Button)
        # Button pads each label line (line-pad) on top of its content width.
        width = button.content_size.width - 2 * button.styles.line_pad
        button.label = progress_label(progress.step, progress.total, width)
        self.query_one(Preview).show_step(run.steps_dir)

    async def finish_generation(self, run: Generation) -> None:
        if run.cancelled:
            self.set_status("Cancelled")
        elif run.proc.returncode == 0:
            saved = Path(run.last_line)
            self.set_status(f"Saved ✓ {saved.name}")
            await self.query_one(Gallery).load(select=saved)
        else:
            self.set_status(f"Failed (exit {run.proc.returncode}) — see log")
            self.query_one("#log", RichLog).add_class("shown")

    def action_quit_safely(self) -> None:
        """Quit, but ask first if work is running; then stop it and tidy up after it."""
        running = self.running_downloads()
        busy = []
        if self.generation:
            busy.append("a generation")
        if running:
            busy.append(pluralize(len(running), "download"))
        if not busy:
            self.exit()
            return

        def stop_if_confirmed(confirmed: bool | None) -> None:
            if not confirmed:
                return
            if self.generation:
                self.generation.cancel()
            for state in running:
                stop_download(state)
            self.exit()

        self.push_screen(Confirm(f"Stop {' and '.join(busy)} and quit?"), stop_if_confirmed)


def main() -> None:
    if not ensure_mflux():
        sys.exit(1)
    ensure_dirs()
    MfluxTUI().run()


if __name__ == "__main__":
    main()
