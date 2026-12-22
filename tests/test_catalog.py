"""Model catalog: quant choice, caching, repo detection, image metadata."""

import json
import os

import pytest
from samples import make_entry

import catalog


def test_longest_prefix_match_prefers_longest():
    table = {"qwen-image": "a", "qwen-image-2.1": "b"}
    assert catalog.longest_prefix_match(table, "qwen-image-2.1-turbo") == "b"
    assert catalog.longest_prefix_match(table, "qwen-image-edit") == "a"


def test_longest_prefix_match_without_match_returns_default():
    assert catalog.longest_prefix_match({"a": 1}, "zzz") is None
    assert catalog.longest_prefix_match({"a": 1}, "zzz", default=7) == 7


def test_quant_name():
    assert catalog.quant_name("bf16") == "bf16"
    assert catalog.quant_name("8") == "8-bit"


def test_suggested_picks_best_quant_within_half_of_ram():
    entry = make_entry(bf16=40, **{"8": 20, "6": 15, "4": 10})
    assert entry.suggested(ram=50) == "8"  # 25 budget: 8-bit (20) fits, bf16 never
    assert entry.suggested(ram=30) == "6"  # 15 budget: 6-bit fits at exactly 15
    assert entry.suggested(ram=22) == "4"
    assert entry.suggested(ram=10) is None


def test_suggested_budget_boundary_is_inclusive():
    assert make_entry(**{"8": 10}).suggested(ram=20) == "8"


def test_suggested_ignores_unknown_size():
    assert make_entry(**{"8": 0}).suggested(ram=100) is None


def test_hf_bases_adds_plain_variant_without_duplicates():
    entry = make_entry()
    entry.upstream = "Tongyi/Z-Image-Turbo"
    assert entry.hf_bases == ("Tongyi/Z-Image-Turbo", "Tongyi/Z-Image")
    entry.upstream = "Qwen/Qwen-Image"
    assert entry.hf_bases == ("Qwen/Qwen-Image",)


def test_note_and_civitai_bases():
    entry = make_entry()
    assert entry.note == "fastest"
    assert entry.civitai_bases == ("Flux.2 Klein 4B", "Flux.2 Klein 4B-base")
    entry.key = "unknown-model"
    assert entry.note == "" and entry.civitai_bases == ()


def test_is_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "MODELS_DIR", tmp_path)
    assert not catalog.is_downloaded("org/m")
    folder = catalog.repo_cache_dir("org/m")
    (folder / "snapshots" / "abc" / "unet").mkdir(parents=True)
    (folder / "snapshots" / "abc" / "unet" / "w.safetensors").write_text("x")
    assert catalog.is_downloaded("org/m")
    (folder / "blobs").mkdir()
    (folder / "blobs" / "x.incomplete").write_text("")
    assert not catalog.is_downloaded("org/m")


def test_cached_round_trip_and_staleness(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "CACHE", tmp_path / "catalog.json")
    assert catalog.cached() == ([], False)
    entry = make_entry(**{"8": 5})
    for built, fresh in ((catalog.time.time(), True), (catalog.time.time() - catalog.MAX_AGE - 1, False)):
        (tmp_path / "catalog.json").write_text(json.dumps(
            {"built": built, "entries": [catalog.asdict(entry)]}))
        entries, is_fresh = catalog.cached()
        assert entries == [entry] and is_fresh is fresh


def test_your_speeds_uses_median(tmp_path, monkeypatch):
    runs = {"a.png": ("repo1", 10), "b.png": ("repo1", 30), "c.png": ("repo1", 11),
            "d.png": ("repo2", 5), "e.png": (None, 5)}
    for name in runs:
        (tmp_path / name).write_text("")
    monkeypatch.setattr(catalog, "read_meta", lambda p: (
        {"model_path": runs[p.name][0], "generation_time_seconds": runs[p.name][1]}))
    assert catalog.your_speeds(tmp_path) == {"repo1": 11, "repo2": 5}


def test_read_meta_missing_exif_is_empty(tmp_path):
    from PIL import Image
    path = tmp_path / "plain.png"
    Image.new("RGB", (2, 2)).save(path)
    assert catalog.read_meta(path) == {}


def test_read_meta_reads_user_comment(tmp_path):
    from PIL import Image
    path = tmp_path / "gen.png"
    exif = Image.Exif()
    exif[catalog.EXIF_IFD] = {catalog.USER_COMMENT: b"ASCII\0\0\0" + json.dumps({"seed": 3}).encode()}
    Image.new("RGB", (2, 2)).save(path, exif=exif)
    assert catalog.read_meta(path) == {"seed": 3}


def test_entry_for_builds_entry_from_listing(monkeypatch):
    monkeypatch.setattr(catalog.shutil, "which", lambda command: "/bin/" + command)
    repos = {"qwen-image-2-1-turbo": {
        "8": {"id": "mflux-community/qwen-image-2-1-turbo-mflux-q8", "downloads": 3, "lastModified": "2026-01-02T00:00"},
        "4": {"id": "mflux-community/qwen-image-2-1-turbo-mflux-q4", "downloads": 4, "lastModified": "2026-03-04T00:00"}}}
    info = {"upstream": "Qwen/Qwen-Image-2.1-Turbo", "stem": None, "aliases": [], "controlnet": False}
    entry = catalog.entry_for("qwen-image-2.1-turbo", info, repos)
    assert (entry.command, entry.downloads, entry.updated) == ("mflux-generate-qwen-2.1", 7, "2026-03-04")
    assert entry.quants["8"] == {"repo": "mflux-community/qwen-image-2-1-turbo-mflux-q8", "size": 0}


@pytest.mark.parametrize("key,info,which", [
    ("qwen-image-edit", {"controlnet": False}, True),     # needs an input image
    ("qwen-image-2.1-turbo", {"controlnet": True}, True),
    ("mystery-model", {"controlnet": False}, True),        # no command known
    ("qwen-image-2.1-turbo", {"controlnet": False}, False),  # command not installed
])
def test_entry_for_skips_models_it_cannot_run(monkeypatch, key, info, which):
    monkeypatch.setattr(catalog.shutil, "which", lambda command: "/bin/x" if which else None)
    assert catalog.entry_for(key, {"stem": None, "aliases": [], "upstream": "u", **info}, {}) is None


def test_entry_for_skips_models_without_published_repos(monkeypatch):
    monkeypatch.setattr(catalog.shutil, "which", lambda command: "/bin/x")
    info = {"upstream": "u", "stem": None, "aliases": [], "controlnet": False}
    assert catalog.entry_for("qwen-image-2.1-turbo", info, {}) is None


def test_read_meta_corrupt_image_is_empty(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not a png")
    assert catalog.read_meta(path) == {}


def test_mflux_python_without_mflux_on_path_says_so(monkeypatch):
    monkeypatch.setattr(catalog.shutil, "which", lambda command: None)
    with pytest.raises(RuntimeError, match="mflux is not installed"):
        catalog.mflux_python()


class FakeSystem:
    """Stands in for PATH lookups and subprocess.run: `found` is what shutil.which knows."""

    def __init__(self, monkeypatch, found, install_ok=True, installs=True):
        monkeypatch.setenv("PATH", os.environ["PATH"])  # ensure_mflux edits PATH: restore it afterwards
        self.found, self.ran, self.install_ok, self.installs = set(found), [], install_ok, installs
        monkeypatch.setattr(catalog.shutil, "which", lambda command: "/bin/" + command if command in self.found else None)
        monkeypatch.setattr(catalog.subprocess, "run", self.run)

    def run(self, command, **kwargs):
        self.ran.append(command)
        if command == catalog.INSTALL_COMMAND:
            if self.installs:
                self.found.add("mflux-generate")
            return type("R", (), {"returncode": 0 if self.install_ok else 1})
        return type("R", (), {"returncode": 0, "stdout": "/uv/bin\n"})  # uv tool dir --bin


def never(prompt):
    raise AssertionError("should not ask")


def test_ensure_mflux_does_nothing_when_installed(monkeypatch):
    system = FakeSystem(monkeypatch, {"mflux-generate"})
    assert catalog.ensure_mflux(never) and system.ran == []


def test_ensure_mflux_installs_with_uv_when_you_say_yes(monkeypatch):
    system = FakeSystem(monkeypatch, {"uv"})
    assert catalog.ensure_mflux(lambda prompt: "y")
    assert catalog.INSTALL_COMMAND in system.ran


def test_ensure_mflux_declined_installs_nothing(monkeypatch):
    system = FakeSystem(monkeypatch, {"uv"})
    assert not catalog.ensure_mflux(lambda prompt: "")
    assert system.ran == []


def test_ensure_mflux_without_uv_explains_instead_of_asking(monkeypatch, capsys):
    FakeSystem(monkeypatch, set())
    assert not catalog.ensure_mflux(never)
    assert "uv tool install mflux" in capsys.readouterr().out


def test_ensure_mflux_reports_a_failed_install(monkeypatch, capsys):
    FakeSystem(monkeypatch, {"uv"}, install_ok=False)
    assert not catalog.ensure_mflux(lambda prompt: "y")
    assert "install failed" in capsys.readouterr().out


def test_ensure_mflux_installed_but_not_on_path_says_how_to_fix(monkeypatch, capsys):
    FakeSystem(monkeypatch, {"uv"}, installs=False)
    assert not catalog.ensure_mflux(lambda prompt: "y")
    assert "uv tool update-shell" in capsys.readouterr().out


@pytest.mark.parametrize("installed,latest,update", [
    ("0.9.1", "0.10.0", True),   # numeric, not string, comparison
    ("0.10.0", "0.10.0", False),
    ("0.11.0", "0.10.0", False),
])
def test_mflux_update_compares_versions_numerically(monkeypatch, installed, latest, update):
    monkeypatch.setattr(catalog, "mflux_python", lambda: "python")
    monkeypatch.setattr(catalog.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": installed + "\n"}))
    monkeypatch.setattr(catalog, "get_json", lambda url: {"info": {"version": latest}})
    assert catalog.mflux_update() == ((installed, latest) if update else None)
