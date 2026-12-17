"""
tiktak §150 step 3: the `-watcher` switch and the recorder that records one
live the watcher found. Going back is "-watcher off + one restart", so both
modes must parse and the default must stay the monitors.
"""

import errno
import json
import sys
import types
from http.client import IncompleteRead

import pytest
import requests

import main
from core.tiktok_recorder import TikTokRecorder
from utils.args_handler import validate_and_parse_args
from utils.custom_exceptions import ArgsParseError, LiveNotFound, TikTokRecorderError
from utils.enums import Mode, TikTokError
from utils.recorder_config import RecorderConfig


def parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["main.py", "-mode", "automatic", *argv])
    return validate_and_parse_args()[0]


def test_watcher_is_off_by_default(monkeypatch, tmp_path):
    args = parse(monkeypatch, "-watchlist", str(tmp_path / "users.txt"))
    assert args.watcher is False


def test_watcher_needs_a_watchlist(monkeypatch):
    with pytest.raises(ArgsParseError):
        parse(monkeypatch, "-user", "alice", "-watcher")


def test_breaker_file_defaults_beside_the_watchlist(tmp_path):
    args = types.SimpleNamespace(watchlist=str(tmp_path / "users.txt"), watcher_state=None)
    assert main.watcher_breaker_path(args) == str(tmp_path / "watcher-breaker.json")
    args.watcher_state = str(tmp_path / "x.json")
    assert main.watcher_breaker_path(args) == str(tmp_path / "x.json")


# --- record_found_live ---------------------------------------------------------


def recorder(tmp_path, monkeypatch, session_file=None, raise_=None):
    cfg = RecorderConfig(mode=Mode.AUTOMATIC, user="alice", cookies={"tt": "anon"},
                         session_cookies_path=session_file)
    r = TikTokRecorder(cfg)
    seen = {}

    def fake_start(user, room_id):
        seen.update(user=user, room=room_id, cookies=dict(r._cookies),
                    events_user=r.tiktok._user)
        if raise_:
            raise raise_

    monkeypatch.setattr(r, "start_recording", fake_start)
    return r, seen


def test_records_the_room_it_was_given(tmp_path, monkeypatch):
    r, seen = recorder(tmp_path, monkeypatch)
    r.record_found_live("42")
    assert seen == {"user": "alice", "room": "42", "cookies": {"tt": "anon"},
                    "events_user": "alice"}


def test_session_cookies_go_in_only_when_asked(tmp_path, monkeypatch):
    jar = tmp_path / "cookies.txt"
    jar.write_text("# Netscape HTTP Cookie File\n"
                   ".tiktok.com\tTRUE\t/\tTRUE\t0\tsessionid\tS\n")
    r, seen = recorder(tmp_path, monkeypatch, session_file=str(jar))
    r.record_found_live("42", use_session=True)
    assert seen["cookies"] == {"tt": "anon", "sessionid": "S"}
    r2, seen2 = recorder(tmp_path, monkeypatch, session_file=str(jar))
    r2.record_found_live("42", use_session=False)
    assert seen2["cookies"] == {"tt": "anon"}


def test_nothing_to_record_is_not_a_crash(tmp_path, monkeypatch):
    r, _ = recorder(tmp_path, monkeypatch, raise_=LiveNotFound(TikTokError.RETRIEVE_LIVE_URL))
    r.record_found_live("42")  # returns: exit 0, the watcher rechecks


@pytest.mark.parametrize("fault", [
    json.JSONDecodeError("Expecting value", "", 0),     # a non-JSON room/info
    requests.exceptions.ConnectionError("reset"),       # also an OSError
    ConnectionResetError("reset"), TimeoutError("read"), IncompleteRead(b""),
    TikTokRecorderError("an odd answer"),
])
def test_a_network_blip_in_the_recording_is_not_a_crash(tmp_path, monkeypatch, fault):
    """Review 12-14: a non-JSON room/info at the start counted as a recorder
    death; the monitor called the same thing a recoverable error."""
    r, _ = recorder(tmp_path, monkeypatch, raise_=fault)
    r.record_found_live("42")  # returns: exit 0


@pytest.mark.parametrize("fault", [
    OSError(errno.ENOSPC, "No space left on device"),
    PermissionError(errno.EACCES, "Permission denied"),
    AttributeError("a bug"),
])
def test_a_real_fault_exits_1_through_the_real_recorder(monkeypatch, tmp_path, fault):
    """Review round 2, 12-17: the blip fix caught everything, so on a full disk
    each live was lost with exit 0 and recorder_crashes_total stayed 0."""
    def broken(self, user, room_id):
        raise fault

    monkeypatch.setattr(TikTokRecorder, "start_recording", broken)
    monkeypatch.setattr("utils.logger_manager.use_worker_log_file", lambda *a, **k: None)
    cfg = RecorderConfig(mode=Mode.AUTOMATIC, user="alice")
    with pytest.raises(SystemExit) as e:
        main.record_live(cfg, "42", False)
    assert e.value.code == 1
