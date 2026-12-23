"""
What TikTok sees of us (tiktak, prod 2026-12-22).

TikTok began refusing the room lookup from plain `requests` (0 of 4 got
through) while a Chrome-like client got 4 of 4. Prod had always used plain
`requests`: `is_termux()` meant "Linux with no `ID_LIKE`", and Debian has none.
The same day the anonymous `tt-target-idc` cookie got the Chrome-like client
refused too (1 of 4).
"""

import platform

import pytest
import requests

from http_utils.http_client import HttpClient, network_errors
from utils.utils import is_termux

from test_paused_room import STATUS_ENDED, STATUS_LIVE, _recorder, _run

ANONYMOUS = {"sessionid_ss": "", "tt-target-idc": "useast2a"}


@pytest.fixture
def debian(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr("distro.like", lambda: "")
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    monkeypatch.setenv("PREFIX", "/usr")


def test_debian_is_not_termux(debian):
    assert is_termux() is False


@pytest.mark.parametrize("name,value", [
    ("TERMUX_VERSION", "0.118"),
    ("PREFIX", "/data/data/com.termux/files/usr"),
])
def test_termux_is_termux(debian, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert is_termux() is True


def test_debian_gets_the_chrome_like_client(debian):
    from curl_cffi import Session

    assert isinstance(HttpClient().req, Session)


@pytest.mark.parametrize("cookies", [None, {}, ANONYMOUS])
def test_without_a_login_no_cookie_is_sent(debian, cookies):
    client = HttpClient(cookies=cookies)
    assert not list(client.req.cookies.keys())
    assert not list(client.req_stream.cookies.keys())


@pytest.mark.parametrize("key", ["sessionid", "sessionid_ss"])
def test_a_login_session_is_sent_whole(debian, key):
    client = HttpClient(cookies={**ANONYMOUS, key: "SECRET"})
    assert client.req.cookies.get(key) == "SECRET"
    assert client.req.cookies.get("tt-target-idc") == "useast2a"


@pytest.mark.parametrize("name", ["ConnectionError", "Timeout", "SSLError"])
def test_a_curl_network_fault_does_not_end_a_recording(debian, tmp_path, monkeypatch, name):
    """The recording loop caught `requests` errors only; a curl one fell into
    its catch-all, which stops the recording."""
    errors = pytest.importorskip("curl_cffi.requests.exceptions")
    fault = getattr(errors, name)("reset")
    assert not isinstance(fault, requests.RequestException)
    rec = _recorder(tmp_path, [], [])
    answers = iter([STATUS_LIVE, fault, STATUS_LIVE, STATUS_ENDED])

    def alive(room_id):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        rec.tiktok.last_room_status = answer
        return answer == STATUS_LIVE

    rec.tiktok.is_room_alive.side_effect = alive
    rec.tiktok.download_live_stream.side_effect = lambda url: iter([b"x" * 1024])
    _run(rec)
    assert rec.tiktok.download_live_stream.call_count == 2, "the fault ended it"
    assert network_errors()
