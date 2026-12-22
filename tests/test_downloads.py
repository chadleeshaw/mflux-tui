"""Downloads and the on-disk bookkeeping around them."""

import asyncio
import json

import pytest

from mflux_tui import downloads, lora_search


@pytest.mark.parametrize("size,text", [
    (0, "0 B"), (1023, "1023 B"), (1024, "1 KB"), (1536, "2 KB"),
    (1024**2, "1.0 MB"), (5 * 1024**3, "5.0 GB"), (2048 * 1024**3, "2048.0 GB"),
])
def test_format_size_picks_unit_and_decimals(size, text):
    assert downloads.format_size(size) == text


def test_trigger_words(tmp_path):
    lora = tmp_path / "x.safetensors"
    assert downloads.trigger_words(lora) == []
    lora.with_suffix(".json").write_text(json.dumps({"trigger": ["lenovo", "style"]}))
    assert downloads.trigger_words(lora) == ["lenovo", "style"]
    lora.with_suffix(".json").write_text("{not json")
    assert downloads.trigger_words(lora) == []


def test_remove_cached_repo_keeps_blobs_shared_with_other_repos(tmp_path):
    shared_store = tmp_path / "hub" / "blobs"
    shared_store.mkdir(parents=True)
    shared, only_a = shared_store / "shared", shared_store / "only_a"
    shared.write_text("s")
    only_a.write_text("a")
    for name, blobs in (("models--org--a", (shared, only_a)), ("models--org--b", (shared,))):
        snap = tmp_path / "hub" / name / "snapshots" / "rev"
        snap.mkdir(parents=True)
        for blob in blobs:
            (snap / blob.name).symlink_to(blob)
    downloads.remove_cached_repo(tmp_path / "hub" / "models--org--a")
    assert shared.exists() and not only_a.exists()
    assert not (tmp_path / "hub" / "models--org--a").exists()
    assert downloads.disk_size(tmp_path / "hub" / "models--org--b") == 1


class FakeApp:
    def __init__(self):
        self.downloads, self.finished = {}, []

    def download_finished(self, key):
        self.finished.append(key)


def test_download_lora_installs_file_and_sidecar(tmp_path):
    source = tmp_path / "src.safetensors"
    source.write_bytes(b"x" * 10)
    dest = tmp_path / "loras" / "model" / "a.safetensors"
    result = lora_search.LoraResult("Civitai", "A", "me", 1, False, 0, "http://page", trigger=["trig"])
    app = FakeApp()
    asyncio.run(downloads.download_lora(app, result, source.as_uri(), dest))
    state = app.downloads[str(dest)]
    assert (state.ended, state.error, state.done) == (True, None, 10)
    assert dest.read_bytes() == b"x" * 10
    assert downloads.trigger_words(dest) == ["trig"]
    assert app.finished == [str(dest)]


def test_download_lora_failure_reports_error_and_leaves_no_part_file(tmp_path):
    dest = tmp_path / "a.safetensors"
    app = FakeApp()
    asyncio.run(downloads.download_lora(app, None, (tmp_path / "missing").as_uri(), dest))
    state = app.downloads[str(dest)]
    assert state.ended and state.error
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def test_stop_download_marks_state_and_terminates_process():
    class Proc:
        returncode, terminated = None, False

        def terminate(self):
            self.terminated = True

    state = downloads.DownloadState(name="m", kind="model", proc=Proc())
    downloads.stop_download(state)
    assert state.stop and state.proc.terminated


def test_sign_in_hint_only_for_civitai_401():
    assert "CIVITAI_TOKEN" in downloads.sign_in_hint("https://civitai.com/x", Exception("HTTP Error 401"))
    assert downloads.sign_in_hint("https://civitai.com/x", Exception("HTTP Error 500")) == ""
    assert downloads.sign_in_hint("https://huggingface.co/x", Exception("HTTP Error 401")) == ""


def test_failure_message(tmp_path):
    log = tmp_path / "log"
    state = downloads.DownloadState(name="m", kind="model")
    log.write_text("progress\nboom\n")
    ok, failed = type("P", (), {"returncode": 0}), type("P", (), {"returncode": 3})
    assert downloads.failure_message(ok, state, log) is None
    assert downloads.failure_message(failed, state, log) == "boom"
    log.write_text("")
    assert downloads.failure_message(failed, state, log) == "exit 3"
    state.stop = True
    log.write_text("boom")
    assert downloads.failure_message(failed, state, log) is None


@pytest.mark.parametrize("url,token_sent", [
    ("https://civitai.com/api/download/models/1", True),
    ("https://www.civitai.com/api/download/models/1", True),
    ("https://other.example/?r=civitai.com", False),
    ("https://civitai.com.evil.example/x", False),
])
def test_civitai_token_goes_only_to_civitai(monkeypatch, url, token_sent):
    monkeypatch.setenv("CIVITAI_TOKEN", "secret")
    assert ("token=secret" in downloads.authorized_request(url).full_url) is token_sent


def test_hf_token_is_a_header_for_huggingface_only(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    assert downloads.authorized_request("https://huggingface.co/a/b").get_header("Authorization") == "Bearer secret"
    assert downloads.authorized_request("https://other.example/?r=huggingface.co").get_header("Authorization") is None
