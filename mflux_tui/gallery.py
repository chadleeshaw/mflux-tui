"""The output/ gallery: its list widget, folder/image rows, captions and modal dialogs."""

import os
import subprocess
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Center, Vertical
from textual.events import Click
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Footer, Input, Label, ListItem, ListView
from textual_image.widget import HalfcellImage
from textual_image.widget import Image as TerminalImage

from .catalog import read_meta
from .common import OUTPUT
from .widgets import Confirm

# Orca's terminal garbles graphics-protocol images; use text-cell rendering there.
ORCA = os.environ.get("MFLUX_TUI_HALFCELL") or os.environ.get("TERM_PROGRAM") == "Orca"
ImageWidget = HalfcellImage if ORCA else TerminalImage


def lora_summary(meta: dict) -> str:
    paths = meta.get("lora_paths") or []
    scales = meta.get("lora_scales") or [1.0] * len(paths)
    return ", ".join(f"{Path(p).stem} ×{s}" for p, s in zip(paths, scales))


def inside_output(path: Path) -> bool:
    """Gallery operations never reach past output/ (resolve() also defeats symlinks and ..)."""
    return path.resolve().is_relative_to(OUTPUT.resolve())


def display_path(folder: Path) -> str:
    """Folder as the gallery shows it: /, /trips, /trips/2026."""
    return "/" + folder.relative_to(OUTPUT).as_posix().removeprefix(".")


def is_visible_folder(path: Path) -> bool:
    return path.is_dir() and not path.name.startswith(".")


def move_targets(image: Path) -> list[Path]:
    """Every folder an image can move to: output/ and its subfolders, but not where it is now."""
    subfolders = sorted((d for d in OUTPUT.rglob("*")
                         if d.is_dir() and not any(p.startswith(".") for p in d.relative_to(OUTPUT).parts)),
                        key=lambda d: display_path(d).lower())
    return [folder for folder in [OUTPUT, *subfolders] if folder != image.parent]


def image_details(meta: dict, filename: str) -> Text:
    """The caption for an image. Text, not markup: prompts may contain [brackets]."""
    seconds = meta.get("generation_time_seconds")
    rows = [
        ("Model", meta.get("model", "").split("/")[-1]),
        ("Seed", meta.get("seed")),  # 0 is a real seed
        ("Size", f"{meta['width']}×{meta['height']}" if meta.get("width") else None),
        ("Steps", meta.get("steps")),
        ("LoRA", lora_summary(meta)),
        ("Time", f"{seconds:.0f}s" if seconds else None),
        ("Created", meta.get("created_at", "")[:16].replace("T", " ")),
        ("File", filename),
    ]
    details = Text.assemble(("Prompt\n", "bold"), (meta.get("prompt") or "—") + "\n\n")
    if negative := meta.get("negative_prompt"):
        details.append("Negative\n", "bold")
        details.append(negative + "\n\n")
    for key, value in rows:
        if value not in (None, ""):
            details.append(f"{key:<8}", "bold")
            details.append(f"{value}\n")
    return details


class Kind(StrEnum):
    UP = "up"  # the parent folder
    FOLDER = "folder"
    IMAGE = "image"


class GalleryItem(ListItem):
    """A gallery row: the parent folder, a subfolder or an image."""

    def __init__(self, kind: Kind, path: Path) -> None:
        label = {Kind.UP: "↩ ..", Kind.FOLDER: f"📁 {path.name}"}.get(kind, path.stem)
        super().__init__(Label(label, shrink=True, markup=False))
        self.kind, self.path = kind, path

    @cached_property
    def meta(self) -> dict:
        """The image's stored settings, read on first use instead of while listing the folder."""
        return read_meta(self.path) if self.kind == Kind.IMAGE else {}

    @property
    def caption(self) -> str | Text:
        if self.kind == Kind.IMAGE:
            return image_details(self.meta, self.path.name)
        if self.kind == Kind.UP:
            return f"Up to {display_path(self.path)}\n\nEnter to open"
        images = len(list(self.path.glob("*.png")))
        folders = sum(1 for d in self.path.iterdir() if is_visible_folder(d))
        return f"Folder {display_path(self.path)}\n\n{images} images, {folders} folders\n\nEnter to open"


def gallery_items(folder: Path) -> list[GalleryItem]:
    """.. (below the root), subfolders, then images newest first."""
    items = [GalleryItem(Kind.UP, folder.parent)] if folder != OUTPUT else []
    items += [GalleryItem(Kind.FOLDER, d) for d in sorted(folder.iterdir(), key=lambda d: d.name.lower())
              if is_visible_folder(d)]
    items += [GalleryItem(Kind.IMAGE, p) for p in sorted(folder.glob("*.png"),
                                                      key=lambda p: p.stat().st_mtime, reverse=True)]
    return items


class Gallery(ListView):
    """The output/ folder browser. Enter or a double click opens a folder or remixes an image; a single
    click only previews. File keys are plain letters here, so they never fire while typing a prompt."""

    BINDINGS = [
        Binding("enter", "select_cursor", "Open/Remix", key_display="⏎"),
        Binding("space", "open", "Full size", key_display="␣"),
        Binding("r", "rename", "Rename"),
        Binding("m", "move", "Move"),
        Binding("n", "new_folder", "New folder"),
        Binding("d", "delete", "Delete"),
        Binding("delete", "delete", show=False),
        Binding("backspace", "up", "Up", show=False),
    ]

    class Remix(Message):
        """An image was activated: load its settings into the controls."""

        def __init__(self, item: "GalleryItem") -> None:
            super().__init__()
            self.item = item

    class Shown(Message):
        """The row to preview changed; None when the folder has nothing in it."""

        def __init__(self, item: "GalleryItem | None") -> None:
            super().__init__()
            self.item = item

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.cwd = OUTPUT  # the folder shown, always inside OUTPUT

    async def load(self, select: Path | None = None) -> None:
        """Show self.cwd, with `select` highlighted if it's in there."""
        if not self.cwd.is_dir() or not inside_output(self.cwd):
            self.cwd = OUTPUT
        self.border_title = f"Gallery {display_path(self.cwd)}"
        old_index = self.index or 0
        items = gallery_items(self.cwd)
        # clear() and extend() are async: without awaiting, the new items race the removal.
        await self.clear()
        await self.extend(items)
        if not items:
            self.post_message(self.Shown(None))
            return
        paths = [item.path for item in items]
        self.index = paths.index(select) if select in paths else min(old_index, len(items) - 1)
        self.post_message(self.Shown(self.children[self.index]))

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.item is not None:
            self.post_message(self.Shown(event.item))

    def file_item(self) -> GalleryItem | None:
        """The highlighted folder or image. The ".." row can't be renamed, deleted or shown in Finder."""
        item = self.highlighted_child
        return None if item is None or item.kind == Kind.UP else item

    def on_click(self, event: Click) -> None:
        """A double click is Enter; the first click already highlighted the row."""
        if event.chain == 2:
            self.action_select_cursor()

    def action_select_cursor(self) -> None:
        if self.highlighted_child is not None:
            self.call_later(self.activate, self.highlighted_child)  # activate is async

    async def activate(self, item: GalleryItem) -> None:
        if item.kind == Kind.IMAGE:
            self.post_message(self.Remix(item))
            return
        came_from = self.cwd
        self.cwd = item.path
        # Going up: land on the folder we just left.
        await self.load(select=came_from if item.kind == Kind.UP else None)

    async def action_up(self) -> None:
        if self.cwd != OUTPUT:
            came_from, self.cwd = self.cwd, self.cwd.parent
            await self.load(select=came_from)

    def action_open(self) -> None:
        """Images open full screen in the terminal; folders open in Finder."""
        item = self.file_item()
        if item is None:
            return
        if item.kind == Kind.FOLDER:
            subprocess.Popen(["open", str(item.path)])
            return
        images = [child.path for child in self.children if child.kind == Kind.IMAGE]

        async def on_view_closed(_) -> None:
            # Follow the last image viewed, then repaint over any graphics leftovers.
            await self.load(select=view.images[view.index])
            self.screen.refresh(repaint=True)

        view = FullView(images, images.index(item.path))
        self.app.push_screen(view, on_view_closed)

    def action_delete(self) -> None:
        item = self.file_item()
        if item is None:
            return
        if item.kind == Kind.FOLDER and any(item.path.iterdir()):
            self.notify("Only empty folders can be deleted — move or delete what's inside first",
                        severity="warning")
            return

        async def delete_if_confirmed(confirmed: bool | None) -> None:
            if not confirmed:
                return
            if item.kind == Kind.FOLDER:
                item.path.rmdir()
            else:
                item.path.unlink(missing_ok=True)
            self.notify(f"Deleted {item.path.name}")
            await self.load()

        what = "empty folder " if item.kind == Kind.FOLDER else ""
        self.app.push_screen(Confirm(f"Delete {what}{item.path.name}?"), delete_if_confirmed)

    def action_new_folder(self) -> None:
        async def create_folder(name: str | None) -> None:
            folder = self.checked_name(name)
            if folder is None:
                return
            folder.mkdir()
            await self.load(select=folder)

        self.app.push_screen(AskName(f"New folder in {display_path(self.cwd)}"), create_folder)

    def checked_name(self, name: str | None, suffix: str = "") -> Path | None:
        """The path `name` would have in this folder, or None (with a toast) if it can't be used."""
        if not name:
            return None
        path = self.cwd / (name + suffix)
        if "/" in name or name.startswith(".") or not inside_output(path):
            self.notify("Use a plain name: no slashes, and not starting with a dot", severity="warning")
            return None
        if path.exists():
            self.notify(f"{path.name} already exists", severity="warning")
            return None
        return path

    def action_rename(self) -> None:
        item = self.file_item()
        if item is None:
            return
        # Images keep their .png: the name box holds only the stem.
        suffix = item.path.suffix if item.kind == Kind.IMAGE else ""
        current_name = item.path.stem if suffix else item.path.name

        async def apply_rename(name: str | None) -> None:
            if name in (current_name, item.path.name):
                return
            dest = self.checked_name(name, suffix)
            if dest is None:
                return
            item.path.rename(dest)
            await self.load(select=dest)

        self.app.push_screen(AskName(f"Rename {item.path.name}", current_name), apply_rename)

    def action_move(self) -> None:
        item = self.highlighted_child
        if item is None or item.kind != Kind.IMAGE:
            self.notify("Highlight an image to move", severity="warning")
            return
        folders = move_targets(item.path)
        if not folders:
            self.notify("No other folders yet — n makes one", severity="warning")
            return

        async def move_image(folder: Path | None) -> None:
            if folder is None:
                return
            dest = folder / item.path.name
            if not inside_output(dest):
                return
            if dest.exists():
                self.notify(f"{display_path(folder)} already has {item.path.name}", severity="warning")
                return
            item.path.rename(dest)
            self.notify(f"Moved to {display_path(folder)}")
            await self.load()

        self.app.push_screen(PickFolder(f"Move {item.path.name} to…", folders), move_image)


class FullView(ModalScreen):
    """The image filling the terminal. Left/right step through the folder's images."""

    CSS = """
    FullView { align: center middle; background: $background; }
    FullView Center { height: 1fr; }
    FullView Image { width: auto; height: 1fr; }
    FullView #full-caption { width: 1fr; height: 1; content-align: center middle; color: $text-muted; }
    """
    BINDINGS = [
        # Space toggles like Quick Look; Esc still works as a way out.
        Binding("space", "dismiss", "Back", key_display="␣"),
        Binding("escape,ctrl+o", "dismiss", show=False),
        ("left", "step(-1)", "Previous"), ("right", "step(1)", "Next"),
        ("p", "preview", "Open in Preview"),
    ]

    def __init__(self, images: list[Path], index: int) -> None:
        super().__init__()
        self.images, self.index = images, index

    def compose(self) -> ComposeResult:
        with Center():
            yield ImageWidget(self.images[self.index], id="full")
        yield Label("", id="full-caption", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        self.update_caption()

    def update_caption(self) -> None:
        self.query_one("#full-caption", Label).update(
            f"{self.images[self.index].name}  ·  {self.index + 1} of {len(self.images)}")

    def action_step(self, delta: int) -> None:
        self.index = (self.index + delta) % len(self.images)
        self.query_one("#full", ImageWidget).image = self.images[self.index]
        self.update_caption()
        self.call_after_refresh(self.refresh, repaint=True)  # clear graphics leftovers

    def action_preview(self) -> None:
        subprocess.Popen(["open", str(self.images[self.index])])


class AskName(ModalScreen[str | None]):
    CSS = """
    AskName { align: center middle; }
    #ask { width: 60; height: auto; padding: 1 2; border: thick $primary; background: $surface; }
    #ask Input { margin-top: 1; }
    """
    BINDINGS = [("escape", "dismiss(None)", "Cancel")]

    def __init__(self, question: str, value: str = "") -> None:
        super().__init__()
        self.question, self.value = question, value

    def compose(self) -> ComposeResult:
        with Vertical(id="ask"):
            yield Label(self.question, markup=False)
            yield Input(self.value, placeholder="name, Enter to save, Esc to cancel")

    @on(Input.Submitted)
    def submit(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip())


class PickFolder(ModalScreen[Path | None]):
    CSS = """
    PickFolder { align: center middle; }
    #pick { width: 60; height: 24; padding: 1 2; border: thick $primary; background: $surface; }
    #pick ListView { height: 1fr; margin-top: 1; }
    """
    BINDINGS = [("escape", "dismiss(None)", "Cancel")]

    def __init__(self, question: str, folders: list[Path]) -> None:
        super().__init__()
        self.question, self.folders = question, folders

    def compose(self) -> ComposeResult:
        with Vertical(id="pick"):
            yield Label(self.question, markup=False)
            yield ListView(*(ListItem(Label(display_path(f), markup=False)) for f in self.folders))

    @on(ListView.Selected)
    def pick(self, event: ListView.Selected) -> None:
        self.dismiss(self.folders[event.list_view.index])
