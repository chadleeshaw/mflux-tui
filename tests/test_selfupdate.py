"""Finding and installing a newer mflux-tui release."""

import asyncio
import io
import urllib.error

import pytest

from mflux_tui import selfupdate

WHEEL = selfupdate.DOWNLOAD_PREFIX + "v0.2.0/mflux_tui-0.2.0-py3-none-any.whl"


def release(tag="v0.2.0", url=WHEEL):
    return {"tag_name": tag, "assets": [{"name": "mflux_tui-0.2.0.tar.gz", "browser_download_url": url + ".tar"},
                                        {"name": "mflux_tui-0.2.0-py3-none-any.whl", "browser_download_url": url}]}


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(selfupdate, "installed_version", lambda: "0.1.0")


def test_a_newer_release_is_offered_with_its_wheel(monkeypatch, installed):
    monkeypatch.setattr(selfupdate, "get_json", lambda url: release())
    assert selfupdate.app_update() == selfupdate.AppUpdate("0.1.0", "0.2.0", WHEEL)


@pytest.mark.parametrize("tag", ["v0.1.0", "v0.0.9"])
def test_the_same_or_an_older_release_is_not(monkeypatch, installed, tag):
    monkeypatch.setattr(selfupdate, "get_json", lambda url: release(tag))
    assert selfupdate.app_update() is None


def test_a_wheel_from_somewhere_else_is_refused(monkeypatch, installed):
    monkeypatch.setattr(selfupdate, "get_json", lambda url: release(url="https://evil.example/x.whl"))
    assert selfupdate.app_update() is None


def test_no_release_yet_is_not_an_error(monkeypatch, installed):
    def missing(url):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO())
    monkeypatch.setattr(selfupdate, "get_json", missing)
    assert selfupdate.app_update() is None


def test_other_http_errors_are_raised(monkeypatch, installed):
    def limited(url):
        raise urllib.error.HTTPError(url, 403, "rate limited", {}, io.BytesIO())
    monkeypatch.setattr(selfupdate, "get_json", limited)
    with pytest.raises(urllib.error.HTTPError):
        selfupdate.app_update()


def test_a_checkout_never_checks(monkeypatch):
    monkeypatch.setattr(selfupdate, "installed_version", lambda: None)
    monkeypatch.setattr(selfupdate, "get_json", lambda url: pytest.fail("should not ask GitHub"))
    assert selfupdate.app_update() is None


def test_install_update_runs_uv_with_the_wheel(monkeypatch):
    ran = []

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*command, **kwargs):
        ran.append(command)
        return Proc()

    monkeypatch.setattr(selfupdate.asyncio, "create_subprocess_exec", fake_exec)
    assert asyncio.run(selfupdate.install_update(selfupdate.AppUpdate("0.1.0", "0.2.0", WHEEL))) is None
    assert ran == [(*selfupdate.INSTALL_COMMAND, WHEEL)]


def test_install_update_reports_uvs_last_line(monkeypatch):
    class Proc:
        returncode = 2

        async def communicate(self):
            return b"", b"resolving\nerror: no such wheel\n"

    async def fake_exec(*command, **kwargs):
        return Proc()

    monkeypatch.setattr(selfupdate.asyncio, "create_subprocess_exec", fake_exec)
    assert asyncio.run(selfupdate.install_update(selfupdate.AppUpdate("0.1.0", "0.2.0", WHEEL))) == "error: no such wheel"
