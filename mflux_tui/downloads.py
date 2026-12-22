"""Downloading models and LoRAs, and the on-disk bookkeeping that goes with them."""

import asyncio
import json
import os
import shutil
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .catalog import mflux_python, repo_cache_dir
from .common import MODELS_DIR, USER_AGENT


@dataclass
class DownloadState:
    """Progress of one model or LoRA download, shared between its worker and the screens."""

    name: str
    kind: str  # "model" or "lora"
    total: int = 0
    done: int = 0
    proc: asyncio.subprocess.Process | None = None  # model downloads run in a subprocess
    stop: bool = False
    ended: bool = False
    error: str | None = None


class DownloadHost(Protocol):
    """What the download workers need from the app that runs them."""

    downloads: dict[str, DownloadState]

    def download_finished(self, key: str) -> None: ...


SIZE_UNITS = ("B", "KB", "MB", "GB")


def format_size(size: float) -> str:
    unit = 0
    while size >= 1024 and unit < len(SIZE_UNITS) - 1:
        size /= 1024
        unit += 1
    decimals = 0 if SIZE_UNITS[unit] in ("B", "KB") else 1
    return f"{size:.{decimals}f} {SIZE_UNITS[unit]}"


def linked_files(repo_dir: Path) -> set[Path]:
    """Real files a cached repo uses. Its blobs can be links into a shared store
    (models/hub/blobs), so resolve every link instead of sizing the repo folder."""
    return {f.resolve() for f in repo_dir.rglob("*") if f.is_file()}


def disk_size(repo_dir: Path) -> int:
    return sum(f.stat().st_size for f in linked_files(repo_dir))


def remove_cached_repo(repo_dir: Path) -> None:
    """Remove a cached repo plus the shared-store files no other cached repo links to."""
    others = set().union(*(linked_files(d) for d in repo_dir.parent.glob("models--*") if d != repo_dir))
    for target in linked_files(repo_dir) - others:
        if repo_dir not in target.parents:
            target.unlink(missing_ok=True)
    shutil.rmtree(repo_dir, ignore_errors=True)


def sidecar_path(lora: Path) -> Path:
    return lora.with_suffix(".json")


def trigger_words(lora: Path) -> list[str]:
    """Trigger words saved beside an installed LoRA, if its source listed any."""
    try:
        return json.loads(sidecar_path(lora).read_text()).get("trigger", [])
    except (OSError, ValueError):
        return []


def write_sidecar(lora: Path, result) -> None:
    sidecar_path(lora).write_text(json.dumps(
        {"source": result.source_label, "page": result.page, "trigger": result.trigger}, indent=2))


def is_site(url: str, domain: str) -> bool:
    """Compares the host, so a token is never sent to a URL that only mentions the site."""
    host = urllib.parse.urlparse(url).hostname or ""
    return host == domain or host.endswith("." + domain)


def authorized_request(url: str) -> urllib.request.Request:
    """Civitai takes its token as a query parameter, Hugging Face as a bearer header."""
    headers = {"User-Agent": USER_AGENT}
    if is_site(url, "civitai.com") and (token := os.environ.get("CIVITAI_TOKEN")):
        url += ("&" if "?" in url else "?") + "token=" + urllib.parse.quote(token)
    if is_site(url, "huggingface.co") and (token := os.environ.get("HF_TOKEN")):
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def download(url: str, dest: Path, progress) -> None:
    """Stream url to dest via a .part file; progress(done, total) is called per MB."""
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(authorized_request(url), timeout=60) as response, part.open("wb") as out:
        total, done = int(response.headers.get("Content-Length") or 0), 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            progress(done, total)
    part.rename(dest)


def stop_download(state: DownloadState) -> None:
    """Stop a model or LoRA download. A LoRA's partial file is deleted; a model keeps
    what it has, so downloading it again resumes."""
    state.stop = True  # LoRA threads check this per chunk
    if state.proc and state.proc.returncode is None:
        state.proc.terminate()


async def watch_model_download(proc, repo_dir: Path, state: DownloadState) -> None:
    """Until the download process exits, report the bytes on disk once a second."""
    while proc.returncode is None:
        state.done = await asyncio.to_thread(disk_size, repo_dir) if repo_dir.exists() else 0
        try:
            await asyncio.wait_for(proc.wait(), timeout=1)
        except TimeoutError:  # the one-second tick: measure again
            pass


def failure_message(proc, state: DownloadState, log: Path) -> str | None:
    """The last line the download printed if it failed (not stopped by the user), else None."""
    if proc.returncode == 0 or state.stop:
        return None
    lines = log.read_text(errors="replace").strip().splitlines()
    return lines[-1] if lines else f"exit {proc.returncode}"


async def download_model(app: DownloadHost, repo: str, total: int) -> None:
    """Download a model into models/ and track progress in app.downloads[repo].
    Runs as an app worker so it survives the manager closing; quitting the TUI stops
    it, and the next download resumes where it left off."""
    state = app.downloads[repo] = DownloadState(name=repo.split("/")[-1], kind="model", total=total)
    # stderr to a file, not a pipe: huggingface_hub's progress bars would fill an
    # unread pipe and stall the download.
    log = MODELS_DIR / f".download-{repo.replace('/', '--')}.log"
    with log.open("w") as stderr:
        proc = state.proc = await asyncio.create_subprocess_exec(  # state.proc: so quitting can stop it
            str(mflux_python()), "-c",
            f"from huggingface_hub import snapshot_download; snapshot_download({repo!r})",
            env={**os.environ, "HF_HOME": str(MODELS_DIR)},
            stdout=asyncio.subprocess.DEVNULL, stderr=stderr,
        )
        try:
            await watch_model_download(proc, repo_cache_dir(repo), state)
        except asyncio.CancelledError:
            proc.terminate()
            raise
    state.error = failure_message(proc, state, log)
    log.unlink(missing_ok=True)
    state.ended = True
    app.download_finished(repo)


def sign_in_hint(url: str, error: Exception) -> str:
    if is_site(url, "civitai.com") and "401" in str(error):
        return " — set CIVITAI_TOKEN (free key from civitai.com/user/account)"
    return ""


async def download_lora(app: DownloadHost, result, url: str, dest: Path) -> None:
    """Download a LoRA file, tracked in app.downloads like a model, so it survives the
    manager closing and shows the same progress."""
    key = str(dest)
    state = app.downloads[key] = DownloadState(name=dest.stem, kind="lora")

    def progress(done: int, total: int) -> None:
        if state.stop:  # set on quit; a thread can't be cancelled from outside
            raise InterruptedError("stopped")
        state.done, state.total = done, total

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        await asyncio.to_thread(download, url, dest, progress)
        write_sidecar(dest, result)
    except Exception as error:
        dest.with_name(dest.name + ".part").unlink(missing_ok=True)
        state.error = None if state.stop else f"{error}{sign_in_hint(url, error)}"
    state.ended = True
    app.download_finished(key)
