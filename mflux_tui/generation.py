"""One gen.sh run: the subprocess, its live-preview folder, and parsing of its output."""

import asyncio
import os
import re
import shutil
import signal
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from .common import MODELS_DIR

GEN = Path(__file__).with_name("gen.sh")
# tqdm frame, e.g. " 38%|███  | 3/8 [00:19<00:31,  6.3s/it]"
TQDM_PROGRESS = re.compile(r"(\d+)/(\d+) \[[\d:]+<([\d:]+|\?)")


@dataclass
class Progress:
    step: int
    total: int
    left: str | None  # time left, None while tqdm can't tell yet


def parse_progress(frame: str) -> Progress | None:
    """The progress in a tqdm frame, or None if the line is something else."""
    match = TQDM_PROGRESS.search(frame)
    if not match:
        return None
    step, total, left = match.groups()
    return Progress(int(step), int(total), None if left == "?" else left)


class Generation:
    """A running gen.sh. Its process group is its own, so cancel stops mflux too."""

    def __init__(self, proc: asyncio.subprocess.Process, steps_dir: Path) -> None:
        self.proc = proc
        self.steps_dir = steps_dir  # mflux decodes each denoising step into this dir
        self.cancelled = False
        self.last_line = ""  # on success, the saved image's path

    @classmethod
    async def start(cls, args: list[str], output_dir: Path) -> "Generation":
        steps_dir = Path(tempfile.mkdtemp(prefix="mflux-steps-"))
        proc = await asyncio.create_subprocess_exec(
            "bash", str(GEN), *args, "-p", str(steps_dir), "-o", str(output_dir),
            env={**os.environ, "MFLUX_TUI_MODELS": str(MODELS_DIR)},  # gen.sh's weights cache
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        return cls(proc, steps_dir)

    @property
    def running(self) -> bool:
        return self.proc.returncode is None

    def cancel(self) -> None:
        if not self.running:
            return
        self.cancelled = True
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    async def frames(self) -> AsyncIterator[str]:
        """Each line or tqdm frame mflux prints, as it arrives."""
        # tqdm redraws with \r and no newline, so read chunks, not lines.
        buffer = ""
        while chunk := await self.proc.stdout.read(4096):
            buffer += chunk.decode(errors="replace")
            *frames, buffer = re.split(r"[\r\n]", buffer)
            for frame in filter(None, (f.strip() for f in frames)):
                self.last_line = frame
                yield frame
        self.last_line = buffer.strip() or self.last_line

    def cleanup(self) -> None:
        shutil.rmtree(self.steps_dir, ignore_errors=True)
