"""
tiktak §150 step 3: the watcher process around the core (`core/watcher.py`).

`test_watcher_core.py` pins the eight rules on the pure core. These tests pin
what the process adds: the worker pool, the pipe to the supervisor, the saved
breaker file, the watch-list read, the heartbeat (blind list and the breaker's
red as a state, owed item (b)), the stuck-flight exit, and how one TikTok
answer becomes an outcome.

A fake clock drives the core; the worker pool is real, with a fake lookup.
"""

import json
import queue
import threading
import time

import pytest

from core.watcher import (
    Watcher,
    load_breaker,
    look_up,
    save_breaker,
)
from core.watcher_core import Params
from utils.custom_exceptions import LiveNotFound, TikRecUnavailableError, UserLiveError
from utils.enums import TikTokError


# --- fakes -------------------------------------------------------------------


class FakeConn:
    """The watcher's end of the supervisor pipe."""

    def __init__(self):
        self.incoming = queue.Queue()
        self.sent = []
        self.lock = threading.Lock()

    def send(self, msg):
        with self.lock:
            self.sent.append(msg)

    def recv(self):
        msg = self.incoming.get()
        if msg is EOFError:
            raise EOFError
        return msg

    def of(self, kind):
        with self.lock:
            return [m for m in self.sent if m[0] == kind]


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class Lookup:
    """Answers by account; records every call it was asked."""

    def __init__(self, answers=None, default=("no_room", False, None)):
        self.answers = answers or {}
        self.default = default
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, account, kind, use_session):
        with self.lock:
            self.calls.append((account, kind, use_session))
        a = self.answers.get(account, self.default)
        if isinstance(a, BaseException):
            raise a
        return a


FAST = Params(pacer_s=0.0, pacer=False)


def make(tmp_path, accounts="alice 5\nbob 60\n", lookup=None, params=FAST,
         clock=None, wall=None, **kw):
    wl = tmp_path / "users.txt"
    wl.write_text(accounts)
    conn = FakeConn()
    w = Watcher(
        params=params,
        conn=conn,
        look_up=lookup or Lookup(),
        watchlist_path=wl,
        breaker_path=tmp_path / "watcher-breaker.json",
        default_interval_min=5,
        clock=clock or Clock(),
        wall=wall or (lambda: 1_800_000_000.0),
        **kw,
    )
    return w, conn, wl


def pump_until(w, cond, tries=300):
    for _ in range(tries):
        if cond():
            return True
        w.pump(0.01)
    return cond()


def started(w, conn, recording=()):
    w.start()
    conn.incoming.put(("recording", list(recording)))
    assert pump_until(w, lambda: w.core.ready)


# --- the breaker file --------------------------------------------------------


def test_breaker_file_round_trip_converts_wall_and_monotonic(tmp_path):
    p = tmp_path / "b.json"
    # monotonic 500 = wall 2000; pause until monotonic 530 = wall 2030
    save_breaker(p, 530.0, 2, now=500.0, wall=2000.0)
    # after a restart: monotonic 10 = wall 2010 -> 20 s of pause left
    assert load_breaker(p, now=10.0, wall=2010.0, pause_s=10.0) == (30.0, 2)


def test_closed_breaker_and_missing_file_load_as_none(tmp_path):
    p = tmp_path / "b.json"
    assert load_breaker(p, now=0.0, wall=0.0, pause_s=10.0) is None
    save_breaker(p, None, -1, now=0.0, wall=0.0)
    assert load_breaker(p, now=0.0, wall=0.0, pause_s=10.0) is None


def test_garbled_breaker_file_loads_open_never_closed(tmp_path):
    """A file we cannot read must not mean "no ban": the safe reading is one
    short pause and a probe (tallarch's plain dump loaded a torn file closed)."""
    p = tmp_path / "b.json"
    p.write_text('{"paused_until_wa')
    assert load_breaker(p, now=100.0, wall=5.0, pause_s=10.0) == (110.0, 0)


def test_breaker_file_with_an_overflowing_step_loads_open(tmp_path):
    """Review 12-14: int(1e400) raised OverflowError out of start(), at every
    restart, so no account was polled until someone deleted the file."""
    p = tmp_path / "b.json"
    p.write_text('{"v": 1, "paused_until_wall": 1.7e9, "step": 1e400}')
    assert load_breaker(p, now=100.0, wall=5.0, pause_s=10.0) == (110.0, 0)


def test_breaker_save_leaves_no_temp_file(tmp_path):
    p = tmp_path / "b.json"
    save_breaker(p, 10.0, 0, now=0.0, wall=0.0)
    assert [f.name for f in tmp_path.iterdir()] == ["b.json"]


# --- one answer -> one outcome -----------------------------------------------


class Api:
    def __init__(self, signed=None, direct=None, alive=False, url="http://x/flv"):
        self.signed, self.direct, self.alive, self.url = signed, direct, alive, url
        self.used = []

    def _signed_get_room_id_from_user(self, user):
        self.used.append("signed")
        if isinstance(self.signed, BaseException):
            raise self.signed
        return self.signed

    def _direct_get_room_id_from_user(self, user):
        self.used.append("direct")
        if isinstance(self.direct, BaseException):
            raise self.direct
        return self.direct

    def is_room_alive(self, room_id):
        self.used.append("room/info")
        if isinstance(self.alive, BaseException):
            raise self.alive
        return self.alive

    def get_live_url(self, room_id, user=None):
        self.used.append("live_url")
        if isinstance(self.url, BaseException):
            raise self.url
        return self.url


WAF = UserLiveError(TikTokError.WAF_BLOCKED)


@pytest.mark.parametrize("api, kind, want", [
    (Api(signed=WAF), "signed", ("refused", False, None)),
    (Api(direct=WAF), "direct", ("refused", False, None)),
    (Api(signed=TikRecUnavailableError("down")), "signed", ("tikrec_fail", False, None)),
    (Api(signed=None), "signed", ("no_room", False, None)),
    (Api(signed="7"), "signed", ("room", False, "7")),
    (Api(signed="7", alive=True), "signed", ("room", True, "7")),
    (Api(direct="7", alive=True), "direct", ("room", True, "7")),
    (Api(signed="7", alive=True, url=UserLiveError(TikTokError.LIVE_RESTRICTION)),
     "session", ("login_wall", False, "7")),
    (Api(signed=ValueError("junk")), "signed", ("error", False, None)),
    (Api(signed="7", alive=ConnectionError("reset")), "signed", ("error", False, None)),
])
def test_look_up_outcomes(api, kind, want):
    assert look_up(api, "alice", kind) == want


def test_look_up_direct_never_asks_the_signer():
    api = Api(direct=None)
    look_up(api, "alice", "direct")
    assert api.used == ["direct"]


def test_live_room_without_a_stream_url_still_starts_a_recorder():
    """No URL is the recorder's problem, as it was the monitor's: it retries
    and exits; the watcher then rechecks in 2 min. Never "not live"."""
    for url in (None, LiveNotFound(TikTokError.RETRIEVE_LIVE_URL)):
        assert look_up(Api(signed="7", alive=True, url=url), "a", "signed") == ("room", True, "7")


def test_offline_room_makes_no_live_url_call():
    api = Api(signed="7", alive=False)
    look_up(api, "alice", "signed")
    assert "live_url" not in api.used


# --- start-up (rule 8) -------------------------------------------------------


def test_no_call_before_the_supervisor_says_who_is_recording(tmp_path):
    lk = Lookup()
    w, conn, _ = make(tmp_path, lookup=lk)
    w.start()
    for _ in range(20):
        w.pump(0.005)
    assert lk.calls == []
    conn.incoming.put(("recording", []))
    assert pump_until(w, lambda: len(lk.calls) == 2)


def test_an_account_being_recorded_is_not_polled(tmp_path):
    lk = Lookup()
    w, conn, _ = make(tmp_path, lookup=lk)
    started(w, conn, recording=["alice"])
    assert pump_until(w, lambda: len(lk.calls) >= 1)
    for _ in range(20):
        w.pump(0.005)
    assert [c[0] for c in lk.calls] == ["bob"]


def test_a_heartbeat_goes_out_at_start(tmp_path):
    w, conn, _ = make(tmp_path)
    w.start()
    w.pump(0.0)
    assert conn.of("heartbeat")


def test_a_heartbeat_goes_out_as_soon_as_polling_starts(tmp_path):
    """/verify live-fire 12-14: the first beat went out before "ready", so the
    health file said 0 accounts watched for 5 s after every start."""
    w, conn, _ = make(tmp_path)
    w.start()
    w.pump(0.0)
    conn.incoming.put(("recording", []))
    assert pump_until(w, lambda: any(m[1]["ready"] for m in conn.of("heartbeat")))


# --- answers -> supervisor ---------------------------------------------------


def test_live_answer_sends_start_to_the_supervisor(tmp_path):
    lk = Lookup({"alice": ("room", True, "99")})
    w, conn, _ = make(tmp_path, lookup=lk)
    started(w, conn)
    assert pump_until(w, lambda: conn.of("start"))
    assert conn.of("start") == [("start", "alice", "99", False)]


def test_cookies_row_polls_and_records_with_the_session(tmp_path):
    lk = Lookup({"alice": ("room", True, "99")})
    w, conn, _ = make(tmp_path, accounts="alice 5 cookies\n", lookup=lk)
    started(w, conn)
    assert pump_until(w, lambda: conn.of("start"))
    assert lk.calls[0] == ("alice", "signed", True)
    assert conn.of("start") == [("start", "alice", "99", True)]


def test_recorder_ended_from_the_supervisor_brings_the_recheck(tmp_path):
    clock = Clock()
    lk = Lookup()
    w, conn, _ = make(tmp_path, lookup=lk, clock=clock)
    started(w, conn, recording=["alice"])
    assert pump_until(w, lambda: len(lk.calls) == 1)  # bob
    conn.incoming.put(("ended", "alice"))
    for _ in range(10):
        w.pump(0.005)
    assert len(lk.calls) == 1
    clock.t += 121  # rule 7: recheck 2 min after the recorder ends
    assert pump_until(w, lambda: [c[0] for c in lk.calls] == ["bob", "alice"])


def test_refused_answer_saves_the_breaker_open(tmp_path):
    lk = Lookup({"alice": ("refused", False, None), "bob": ("refused", False, None)})
    w, conn, _ = make(tmp_path, lookup=lk)
    started(w, conn)
    path = tmp_path / "watcher-breaker.json"
    assert pump_until(w, lambda: path.exists())
    assert json.loads(path.read_text())["paused_until_wall"] is not None


def test_saved_open_breaker_is_obeyed_after_a_restart(tmp_path):
    clock = Clock(50.0)
    save_breaker(tmp_path / "watcher-breaker.json", 80.0, 1, now=50.0, wall=1_800_000_000.0)
    lk = Lookup()
    w, conn, _ = make(tmp_path, lookup=lk, clock=clock)
    started(w, conn)
    for _ in range(20):
        w.pump(0.005)
    assert lk.calls == []  # 30 s of pause left
    clock.t += 31
    assert pump_until(w, lambda: len(lk.calls) >= 1)


# --- the watch-list ----------------------------------------------------------


def test_watchlist_change_is_picked_up(tmp_path):
    clock = Clock()
    lk = Lookup()
    w, conn, wl = make(tmp_path, accounts="alice 5\n", lookup=lk, clock=clock)
    started(w, conn)
    assert pump_until(w, lambda: len(lk.calls) == 1)
    wl.write_text("alice 5\ncarol 5\n")
    clock.t += w.watchlist_s + 0.1
    assert pump_until(w, lambda: ("carol", "signed", False) in lk.calls)


def test_reload_message_rereads_at_once(tmp_path):
    lk = Lookup()
    w, conn, wl = make(tmp_path, accounts="alice 5\n", lookup=lk)
    started(w, conn)
    assert pump_until(w, lambda: len(lk.calls) == 1)
    wl.write_text("alice 5\ncarol 5\n")
    conn.incoming.put(("reload",))
    assert pump_until(w, lambda: ("carol", "signed", False) in lk.calls)


def test_unreadable_watchlist_keeps_the_accounts(tmp_path):
    """A missing file is no instruction, as in the supervisor: an empty roster
    would stop every poll."""
    clock = Clock()
    w, conn, wl = make(tmp_path, clock=clock)
    started(w, conn)
    wl.unlink()
    clock.t += w.watchlist_s + 0.1
    w.pump(0.0)
    assert sorted(w.core.acc) == ["alice", "bob"]


def test_ended_before_the_watchlist_loads_is_not_lost(tmp_path):
    """Review 12-14: "recording" waits for the first watch-list; an "ended" in
    that window was dropped, so the account stayed "recording" for good."""
    clock = Clock()
    lk = Lookup()
    w, conn, wl = make(tmp_path, accounts="alice 5\n", lookup=lk, clock=clock)
    wl.unlink()
    w.start()
    conn.incoming.put(("recording", ["alice"]))
    conn.incoming.put(("ended", "alice"))
    for _ in range(10):
        w.pump(0.005)
    wl.write_text("alice 5\n")
    clock.t += w.watchlist_s + 0.1
    assert pump_until(w, lambda: [c[0] for c in lk.calls] == ["alice"])


def test_switch_lines_are_not_accounts(tmp_path):
    w, conn, _ = make(tmp_path, accounts="#@ liveness 1\nalice 5\n")
    started(w, conn)
    assert sorted(w.core.acc) == ["alice"]


# --- the heartbeat -----------------------------------------------------------


def test_heartbeat_counts_accounts_and_recorders(tmp_path):
    w, conn, _ = make(tmp_path)
    started(w, conn, recording=["bob"])
    hb = w.heartbeat()
    assert hb["accounts"] == 2 and hb["recording"] == 1 and hb["ready"] is True


def test_heartbeat_names_every_account_it_holds(tmp_path):
    """tiktak §150: a count is not names. 202 of 202 with one account in and
    one out of the list reads green, while the new one is never polled."""
    w, conn, wl = make(tmp_path)
    started(w, conn, recording=["bob"])
    assert w.heartbeat()["watching"] == ["alice", "bob"]  # a recording one too
    wl.write_text("alice 5\ncarol 5\n")
    conn.incoming.put(("reload",))
    assert pump_until(w, lambda: "carol" in w.core.acc)
    assert w.heartbeat()["watching"] == ["alice", "carol"]


def test_heartbeat_lists_blind_accounts_with_reason_and_start(tmp_path):
    clock = Clock()
    lk = Lookup({"alice": ("refused", False, None)})
    w, conn, _ = make(tmp_path, accounts="alice 1\n", lookup=lk, clock=clock,
                      params=Params(pacer=False, breaker=False))
    started(w, conn)
    for _ in range(4):
        clock.t += 61
        assert pump_until(w, lambda n=len(lk.calls): len(lk.calls) > n)
    blind = w.heartbeat()["blind"]
    assert [b["user"] for b in blind] == ["alice"]
    assert blind[0]["reason"] == "waf" and blind[0]["polls"] >= 3
    assert blind[0]["since"] < 1_800_000_000.0


def test_breaker_red_is_a_state_that_clears(tmp_path):
    """Owed item (b): red is read from the breaker as it is now, in every
    heartbeat, so no restart can leave a red without its "closed"."""
    clock = Clock()
    p = Params(pacer=False, pause_s=10, ceiling_s=10, red_after_s=100)
    lk = Lookup({"alice": ("refused", False, None)})
    w, conn, _ = make(tmp_path, accounts="alice 5\n", lookup=lk, clock=clock, params=p)
    started(w, conn)
    assert pump_until(w, lambda: w.heartbeat()["breaker"]["open"])
    for _ in range(12):  # each probe refused: open for 120 s
        clock.t += 11
        n = len(lk.calls)
        assert pump_until(w, lambda: len(lk.calls) > n and not w.core.probe_out)
    hb = w.heartbeat()["breaker"]
    assert hb["red"] is True and hb["open_for_s"] >= 100
    lk.answers["alice"] = ("no_room", False, None)
    clock.t += 11
    assert pump_until(w, lambda: not w.heartbeat()["breaker"]["open"])
    assert w.heartbeat()["breaker"]["red"] is False


def test_heartbeat_counts_calls_refusals_and_lateness(tmp_path):
    lk = Lookup({"alice": ("refused", False, None)})
    w, conn, _ = make(tmp_path, lookup=lk, params=Params(pacer=False, breaker=False))
    started(w, conn)
    assert pump_until(w, lambda: w.heartbeat()["refused_last_hour"] >= 1)
    hb = w.heartbeat()
    assert hb["calls_last_hour"] >= 2
    assert set(hb["late_max_s"]) == {"urgent", "hot", "cold"}


# --- faults ------------------------------------------------------------------


def test_lookup_exception_is_an_error_answer_not_a_dead_worker(tmp_path):
    lk = Lookup({"alice": RuntimeError("boom")})
    w, conn, _ = make(tmp_path, lookup=lk)
    started(w, conn)
    assert pump_until(w, lambda: len(lk.calls) == 2 and not w.core.flights)


def test_a_stuck_call_ends_the_process(tmp_path):
    """A hung thread cannot be killed; the process can (the reason the watcher
    is its own process). It exits, and the supervisor restarts it."""
    gate = threading.Event()
    exits = []

    def hang(account, kind, use_session):
        gate.wait(5)
        return ("no_room", False, None)

    clock = Clock()
    w, conn, _ = make(tmp_path, lookup=hang, clock=clock, flight_limit_s=300,
                      exit_fn=exits.append)
    started(w, conn)
    assert pump_until(w, lambda: len(w.core.flights) == 2)
    clock.t += 301
    w.pump(0.0)
    gate.set()
    assert exits and exits[0] != 0


def test_supervisor_gone_ends_the_loop(tmp_path):
    w, conn, _ = make(tmp_path)
    started(w, conn)
    conn.incoming.put(EOFError)
    assert pump_until(w, lambda: w.closed)
    assert w.pump(0.0) is False
