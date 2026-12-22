"""Project paths and the HTTP helper shared by the catalog, manager and TUI."""

import json
import os
import re
import urllib.request
from pathlib import Path

def env_path(name: str, default: Path) -> Path:
    """The folder named by the environment variable `name` (~ allowed), else `default`."""
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


# Everything lives under one folder; each part can also be moved on its own.
HOME_DIR = env_path("MFLUX_TUI_HOME", Path.home() / "mflux-tui")
MODELS_DIR = env_path("MFLUX_TUI_MODELS", HOME_DIR / "models")  # Hugging Face cache (HF_HOME)
OUTPUT = env_path("MFLUX_TUI_OUTPUT", HOME_DIR / "output")  # the gallery
LORAS = env_path("MFLUX_TUI_LORAS", HOME_DIR / "loras")  # LORAS/<mflux model name>/*.safetensors
USER_AGENT = "mflux-tui"


def ensure_dirs() -> None:
    for folder in (MODELS_DIR, OUTPUT, LORAS):
        folder.mkdir(parents=True, exist_ok=True)


def get_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def version_key(version: str) -> tuple[int, ...]:
    """Orderable form of a version: "0.10.1" > "0.9.3"."""
    return tuple(int(part) for part in re.findall(r"\d+", version))
