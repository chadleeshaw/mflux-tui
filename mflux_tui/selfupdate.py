"""Finding and installing a newer mflux-tui release published on GitHub."""

import asyncio
import urllib.error
from dataclasses import dataclass
from importlib import metadata

from .common import get_json, version_key

REPO = "chadleeshaw/mflux-tui"
LATEST_RELEASE_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
DOWNLOAD_PREFIX = f"https://github.com/{REPO}/releases/download/"
INSTALL_COMMAND = ["uv", "tool", "install", "--force"]  # plus the wheel's URL; upgrade can't follow a URL install


@dataclass
class AppUpdate:
    installed: str
    latest: str
    wheel_url: str


def installed_version() -> str | None:
    """The installed mflux-tui version, or None when running from a checkout."""
    try:
        return metadata.version("mflux-tui")
    except metadata.PackageNotFoundError:
        return None


def app_update() -> AppUpdate | None:
    """The newest release's wheel when it's newer than the installed version, else None.
    None too from a checkout and before the first release exists."""
    installed = installed_version()
    if installed is None:
        return None
    try:
        release = get_json(LATEST_RELEASE_URL)
    except urllib.error.HTTPError as error:
        if error.code == 404:  # no release published yet
            return None
        raise
    latest = release["tag_name"].removeprefix("v")
    wheel_url = next((a["browser_download_url"] for a in release.get("assets", [])
                      if a["name"].endswith(".whl")), None)
    if wheel_url is None or not wheel_url.startswith(DOWNLOAD_PREFIX) or version_key(latest) <= version_key(installed):
        return None
    return AppUpdate(installed, latest, wheel_url)


async def install_update(update: AppUpdate) -> str | None:
    """Install the release with uv. Returns None on success, else the last line uv printed."""
    proc = await asyncio.create_subprocess_exec(
        *INSTALL_COMMAND, update.wheel_url,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode == 0:
        return None
    lines = stderr.decode(errors="replace").strip().splitlines()
    return lines[-1] if lines else f"uv exited with {proc.returncode}"
