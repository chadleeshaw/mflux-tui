"""Project paths and the HTTP helper shared by the catalog, manager and TUI."""

import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def env_path(name: str, default: Path) -> Path:
    """The folder named by the environment variable `name` (~ allowed), else `default`."""
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


# Each folder can be moved with its environment variable.
MODELS_DIR = env_path("MFLUX_TUI_MODELS", ROOT / "models")  # Hugging Face cache (HF_HOME)
OUTPUT = env_path("MFLUX_TUI_OUTPUT", ROOT / "output")  # the gallery
LORAS = env_path("MFLUX_TUI_LORAS", ROOT / "loras")  # LORAS/<mflux model name>/*.safetensors
USER_AGENT = "mflux-tui"


def ensure_dirs() -> None:
    for folder in (MODELS_DIR, OUTPUT, LORAS):
        folder.mkdir(parents=True, exist_ok=True)


def get_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)
