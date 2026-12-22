"""Text-to-image models the installed mflux can run, with Hugging Face stats.

Built from mflux's own model registry plus the quantized repos mflux-community
publishes, and cached in models/catalog.json (rebuilt when older than a day).
"""

import json
import os
import re
import shutil
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .common import MODELS_DIR, get_json, version_key

CACHE = MODELS_DIR / "catalog.json"
MAX_AGE = 24 * 3600
ORG = "mflux-community"

# Registry key prefix → mflux command; the longest matching prefix wins. mflux's
# registry doesn't say which command runs a model, so new families need a line here.
COMMANDS = {
    "dev": "mflux-generate", "schnell": "mflux-generate", "krea-dev": "mflux-generate",
    "krea-2": "mflux-generate-krea2",
    "flux2-": "mflux-generate-flux2", "flux3-": "mflux-generate-flux3",
    "qwen-image-2.1": "mflux-generate-qwen-2.1", "qwen-image": "mflux-generate-qwen",
    "z-image-turbo": "mflux-generate-z-image-turbo", "z-image": "mflux-generate-z-image",
    "ernie-image-turbo": "mflux-generate-ernie-image-turbo", "ernie-image": "mflux-generate-ernie-image",
    "moss-image": "mflux-generate-moss-image", "anima-": "mflux-generate-anima",
    "boogu-": "mflux-generate-boogu", "fibo2": "mflux-generate-fibo2", "fibo": "mflux-generate-fibo",
    "iris-": "mflux-generate-iris", "sensenova": "mflux-generate-sensenova",
    "dreamlite": "mflux-generate-dreamlite", "ming-image": "mflux-generate-ming",
    "lens-": "mflux-generate-lens", "ideogram-4.6": "mflux-generate-ideogram4.6",
    "ideogram-4": "mflux-generate-ideogram4",
}
# Variants that need an input image or a second model: not plain text-to-image.
SKIP = re.compile(r"edit|fill|redux|depth|controlnet|catvton|kontext|seedvr|upscal")

# Registry key prefix → Civitai "baseModel" values, for LoRA search.
KLEIN_4B = ("Flux.2 Klein 4B", "Flux.2 Klein 4B-base")
KLEIN_9B = ("Flux.2 Klein 9B", "Flux.2 Klein 9B-base")
CIVITAI_BASES = {
    "qwen-image-2.1": ("Qwen 2.1",), "qwen-image": ("Qwen",),
    "flux2-klein-4b": KLEIN_4B, "flux2-klein-base-4b": KLEIN_4B,
    "flux2-klein-9b": KLEIN_9B, "flux2-klein-base-9b": KLEIN_9B,
    "flux3": ("Flux.3 Klein", "Flux.3 Klein-base"),
    "moss-image": ("MOSS Image",), "ernie-image": ("Ernie",), "krea-2": ("Krea 2",),
    "z-image-turbo": ("ZImageTurbo",), "z-image": ("ZImageBase",), "anima": ("Anima",),
    "boogu": ("Boogu",), "dev": ("Flux.1 D",), "schnell": ("Flux.1 S",), "fibo2": ("Fibo 2.0",),
}
# Hand-written notes for models we've compared; everything else has none.
NOTES = {
    "qwen-image-2.1-turbo": "all-round", "flux2-klein-4b": "fastest",
    "moss-image-sft": "text & posters", "ernie-image-turbo": "high quality, slow",
    "flux3-image-klein": "non-commercial license",
}
# Highest quality first. bf16 is unquantized.
QUANTS = ("bf16", "8", "6", "5", "4", "3")


def quant_name(bits: str) -> str:
    return bits if bits == "bf16" else f"{bits}-bit"


def longest_prefix_match(table: dict, key: str, default=None):
    matches = [prefix for prefix in table if key == prefix or key.startswith(prefix)]
    return table[max(matches, key=len)] if matches else default


@dataclass
class Entry:
    key: str  # mflux registry name, also the --base-model value
    command: str
    upstream: str  # original HF repo, the base LoRAs declare
    quants: dict[str, dict] = field(default_factory=dict)  # bits → {"repo", "size"}
    downloads: int = 0  # last 30 days, all quants together
    updated: str = ""

    @property
    def note(self) -> str:
        return NOTES.get(self.key, "")

    @property
    def hf_bases(self) -> tuple[str, ...]:
        """HF LoRAs name their base model; turbo/distilled variants share the base's LoRAs."""
        plain = re.sub(r"-(Turbo|SFT)$", "", self.upstream)
        return tuple(dict.fromkeys((self.upstream, plain)))

    @property
    def civitai_bases(self) -> tuple[str, ...]:
        return longest_prefix_match(CIVITAI_BASES, self.key, ())

    def suggested(self, ram: int) -> str | None:
        """Best quantized level within half of RAM. Never bf16: 8-bit looks nearly the
        same at about half the memory and runs faster on Apple Silicon."""
        fitting = [q for q in QUANTS[1:] if q in self.quants and 0 < self.quants[q]["size"] <= ram / 2]
        return fitting[0] if fitting else None


DEFAULT_ENTRY = Entry("qwen-image-2.1-turbo", "mflux-generate-qwen-2.1", "Qwen/Qwen-Image-2.1-Turbo",
                {"8": {"repo": f"{ORG}/qwen-image-2-1-turbo-mflux-q8", "size": 0}})


EXIF_IFD, USER_COMMENT = 0x8769, 0x9286  # the Exif sub-directory, and its UserComment tag


def read_meta(path: Path) -> dict:
    """mflux stores its generation settings as JSON in the EXIF UserComment."""
    from PIL import Image  # only the TUI has Pillow; `python3 catalog.py` doesn't need it
    try:
        with Image.open(path) as image:
            raw = image.getexif().get_ifd(EXIF_IFD).get(USER_COMMENT, b"")
        return json.loads(raw[8:])  # skip the 8-byte charset header ("ASCII\0\0\0")
    except (OSError, SyntaxError, ValueError):  # unreadable or truncated image, or no JSON in it
        return {}


def your_speeds(output: Path) -> dict[str, float]:
    """Median seconds per image for each repo, from the images you've generated.
    Median, not mean: one run slowed by other apps shouldn't define a model."""
    times: dict[str, list[float]] = {}
    for image in output.rglob("*.png"):
        meta = read_meta(image)
        if meta.get("model_path") and meta.get("generation_time_seconds"):
            times.setdefault(meta["model_path"], []).append(meta["generation_time_seconds"])
    return {repo: statistics.median(t) for repo, t in times.items()}


def ram_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


# The mflux versions this app is tested with. mflux is 0.x, so a minor release can change its model
# registry, commands, flags or progress output: widen the range only after the tests pass on the new one.
MFLUX_MIN, MFLUX_BELOW = "0.25.0", "0.26"
MFLUX_REQUIREMENT = f"mflux>={MFLUX_MIN},<{MFLUX_BELOW}"
INSTALL_COMMAND = ["uv", "tool", "install", "--force", MFLUX_REQUIREMENT]


def mflux_supported(version: str) -> bool:
    return version_key(MFLUX_MIN) <= version_key(version) < version_key(MFLUX_BELOW)


def mflux_python() -> Path:
    """The python of the venv mflux is installed in."""
    command = shutil.which("mflux-generate")
    if command is None:
        raise RuntimeError("mflux is not installed: mflux-generate is not on PATH")
    return Path(command).resolve().parent / "python"


def installed_mflux_version() -> str | None:
    """None when it can't be read, e.g. mflux was installed some way that has no `python` beside its command."""
    script = "import importlib.metadata as m; print(m.version('mflux'))"
    try:
        out = subprocess.run([str(mflux_python()), "-c", script], capture_output=True, text=True, check=True)
    except (OSError, RuntimeError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def install_mflux(ask, question: str) -> bool:
    """Offer to install the supported mflux with uv; True once it's installed and on PATH."""
    command = " ".join(INSTALL_COMMAND)
    if not shutil.which("uv"):
        print(f"Install uv (https://docs.astral.sh/uv/), then run: {command}")
        return False
    if ask(f"{question} with `{command}`? [y/N] ").strip().lower() != "y":
        return False
    if subprocess.run(INSTALL_COMMAND).returncode != 0:
        print("The install failed; see the output above.")
        return False
    # uv's tool folder may not be on PATH yet; add it for this run (`uv tool update-shell` makes it stick).
    bin_dir = subprocess.run(["uv", "tool", "dir", "--bin"], capture_output=True, text=True).stdout.strip()
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]
    if not shutil.which("mflux-generate"):
        print("Installed, but mflux-generate is still not on PATH. Run `uv tool update-shell` and restart your shell.")
        return False
    return True


def ensure_mflux(ask=input) -> bool:
    """False when there is no mflux to run. Run before the TUI starts: it offers to install mflux when it's
    missing, and to replace a version outside the tested range (declining that only warns)."""
    if not shutil.which("mflux-generate"):
        print("mflux is required, but mflux-generate is not on your PATH.")
        return install_mflux(ask, "Install the supported version")
    version = installed_mflux_version()
    if version is None or mflux_supported(version):
        return True
    print(f"mflux {version} is installed, but mflux-tui is tested with {MFLUX_REQUIREMENT}.")
    if not install_mflux(ask, "Install the supported version"):
        print("Continuing with an unsupported mflux; some things may not work.")
    return True


def registry() -> dict[str, dict]:
    """mflux's built-in model list, read from its own venv."""
    script = (
        "import json; from mflux.models.common.config.model_config import AVAILABLE_MODELS as A; "
        "print(json.dumps({k: {'upstream': c.model_name, 'stem': c.mflux_repo_stem, "
        "'aliases': c.aliases, 'controlnet': bool(c.controlnet_model)} for k, c in A.items()}))"
    )
    out = subprocess.run([str(mflux_python()), "-c", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def listed_repos() -> dict[str, dict[str, dict]]:
    """Quantized repos mflux-community publishes: stem → {bits: Hugging Face listing item}."""
    repos: dict[str, dict[str, dict]] = {}
    for item in get_json(f"https://huggingface.co/api/models?author={ORG}&limit=1000"
                         "&expand[]=downloads&expand[]=lastModified"):
        if match := re.fullmatch(rf"{ORG}/(.+)-mflux-(?:q(\d)|(bf16))", item["id"]):
            repos.setdefault(match[1], {})[match[2] or match[3]] = item
    return repos


def runs_as_text_to_image(key: str, info: dict, command: str | None) -> bool:
    if command is None or info["controlnet"] or SKIP.search(key):
        return False
    return shutil.which(command) is not None


def published_quants(key: str, info: dict, repos: dict[str, dict[str, dict]]) -> dict[str, dict] | None:
    """Repo names use the registry stem, or the key/alias with dots as dashes."""
    stems = [info["stem"], key, *info["aliases"]]
    names = [stem.replace(".", "-") for stem in stems if stem]
    return next((repos[name] for name in names if name in repos), None)


def entry_for(key: str, info: dict, repos: dict[str, dict[str, dict]]) -> Entry | None:
    """The catalog entry for one registry model, or None if mflux can't run it as plain
    text-to-image here or nobody published quantized repos for it."""
    command = longest_prefix_match(COMMANDS, key)
    found = published_quants(key, info, repos)
    if not found or not runs_as_text_to_image(key, info, command):
        return None
    return Entry(
        key=key, command=command, upstream=info["upstream"],
        quants={bits: {"repo": item["id"], "size": 0} for bits, item in found.items()},
        downloads=sum(item.get("downloads", 0) for item in found.values()),
        updated=max(item.get("lastModified", "") for item in found.values())[:10],
    )


def repo_size(repo: str) -> int:
    try:
        return get_json(f"https://huggingface.co/api/models/{repo}?expand[]=usedStorage").get("usedStorage", 0)
    except OSError:
        return 0


def fill_sizes(entries: list[Entry]) -> None:
    """Sizes need one request per repo; the listing doesn't include them."""
    quants = [quant for entry in entries for quant in entry.quants.values()]
    with ThreadPoolExecutor(16) as pool:
        for quant, size in zip(quants, pool.map(repo_size, (quant["repo"] for quant in quants))):
            quant["size"] = size


def build() -> list[Entry]:
    repos = listed_repos()
    entries = [entry for key, info in registry().items() if (entry := entry_for(key, info, repos))]
    fill_sizes(entries)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"built": time.time(), "entries": [asdict(e) for e in entries]}, indent=1))
    return entries


def cached() -> tuple[list[Entry], bool]:
    """(entries from the cache, whether the cache is fresh). No network."""
    try:
        data = json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return [], False
    entries = [Entry(**e) for e in data["entries"]]
    return entries, time.time() - data["built"] < MAX_AGE


def repo_cache_dir(repo: str) -> Path:
    return MODELS_DIR / "hub" / f"models--{repo.replace('/', '--')}"


def is_downloaded(repo: str) -> bool:
    """Has weights and no half-written files. Repos differ in their top-level files
    (model_index.json, mflux_model.json, neither), so don't look for a marker."""
    folder = repo_cache_dir(repo)
    has_weights = any((folder / "snapshots").glob("*/**/*.safetensors"))
    return has_weights and not any(folder.glob("blobs/*.incomplete"))


if __name__ == "__main__":
    for entry in sorted(build(), key=lambda e: e.downloads, reverse=True):
        sizes = ", ".join(f"q{b}={e['size'] / 1e9:.0f}G" for b, e in entry.quants.items())
        print(f"{entry.key:28} {entry.command:34} {entry.downloads:>7} {sizes}")
