"""The preview pane: the highlighted image (or a live generation step) beside its caption."""

from pathlib import Path

from PIL import Image as PILImage
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Label
from textual_image._terminal import get_cell_size

from .gallery import GalleryItem, ImageWidget, Kind

IMAGE_SETTLE_SECS = 0.15
MIN_CAPTION_WIDTH = 30


def load_frame(path: Path) -> PILImage.Image | None:
    """The image in memory (the widget renders lazily, after the file may be gone), or None
    if it can't be read, e.g. mflux is still writing it."""
    try:
        with PILImage.open(path) as frame:
            frame.load()
            return frame.copy()
    except (OSError, SyntaxError):
        return None


class Preview(Horizontal):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.image_px: tuple[int, int] | None = None
        self.settle_timer = None

    def compose(self) -> ComposeResult:
        yield ImageWidget(None, id="image")
        yield Label("", id="caption", markup=False)

    def on_resize(self) -> None:
        self.call_after_refresh(self.fit)

    def set_caption(self, caption: str | Text) -> None:
        self.query_one("#caption", Label).update(caption)

    def show_item(self, item: GalleryItem) -> None:
        if self.settle_timer is not None:
            self.settle_timer.stop()
        if item.kind == Kind.IMAGE:
            # Swapping terminal-graphics images on every key repeat interleaves their escape
            # codes with Textual's redraws, leaving stray text on screen. Wait until the
            # cursor rests, then swap once and repaint.
            self.settle_timer = self.set_timer(IMAGE_SETTLE_SECS, lambda: self.show_image(item.path))
        else:
            self.show_image(None)
        self.set_caption(item.caption)

    def show_nothing(self) -> None:
        self.show_image(None)
        self.set_caption("No images yet")

    def show_image(self, image: Path | None) -> None:
        self.query_one("#image", ImageWidget).image = image
        self.image_px = None
        if image is not None:
            with PILImage.open(image) as header:  # reads the header only
                self.image_px = header.size
        self.fit()
        self.call_after_refresh(self.screen.refresh, repaint=True)

    def show_step(self, steps_dir: Path) -> None:
        """Show the newest step mflux wrote to steps_dir, or the one before it if that is still being written."""
        steps = sorted(steps_dir.glob("*_step*.png"), key=lambda p: p.stat().st_mtime)
        for step in reversed(steps[-2:]):
            if (pixels := load_frame(step)) is None:
                continue
            self.query_one("#image", ImageWidget).image = pixels
            if self.image_px != pixels.size:
                self.image_px = pixels.size
                self.fit()
            self.set_caption(f"Live preview · {step.stem}")
            return

    def fit(self) -> None:
        """Size the image box to the picture's aspect ratio, as large as the preview allows;
        the caption takes whatever width is left."""
        image = self.query_one("#image", ImageWidget)
        if not self.image_px:
            image.styles.width, image.styles.height = "1fr", "1fr"
            return
        box = self.content_size
        cell = get_cell_size()  # pixels per terminal cell, about 1:2
        px_w, px_h = self.image_px
        cells_per_row = (px_w / px_h) * cell.height / cell.width  # columns per row of image
        rows = min(box.height, int((box.width - MIN_CAPTION_WIDTH) / cells_per_row))
        image.styles.width = max(1, round(rows * cells_per_row))
        image.styles.height = max(1, rows)
