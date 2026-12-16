"""
tiktak §150 step 3: the supervisor in watcher mode (`core/watcher_supervisor.py`).

Plan A's shape: one watcher process asks TikTok; the supervisor owns it and one
recorder per live account. What must hold, each a way the old shape failed or
the new one could:

* One recorder per account (§29): a second "start @x" while @x records does
  nothing, so a watcher restart mid-live cannot double-write a file.
* Rule 8: a new watcher hears first which accounts are recording.
* A recorder that ends is reported to the watcher ("ended"), or the account
  is never polled again.
* The watcher is restarted with back-off when it dies or its heartbeat stops
  (§94's lesson: alive is not working).
* Owed item (a): red after N watcher restarts in an hour — the only alarm for
  a crash loop, since the breaker's red resets with each restart.
* The health file keeps its fields, so tiktak's readers keep working.
"""

import json
import multiprocessing
import time

import pytest

from core.watcher_supervisor import ProcessWatcher, WatcherSupervisor


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeWatcher:
    _pids = iter(range(5000, 6000))

    def __init__(self):
        self.sent = []
        self.inbox = []
        self.alive = True
        self.terminated = False
        self.killed = False
        self.pid = next(self._pids)
        self.exitcode = None

    def is_alive(self):
        return self.alive

    def send(self, msg):
        if not self.alive:
            raise BrokenPipeError
        self.sent.append(msg)

    def poll(self, timeout=0):
        return bool(self.inbox)

    def recv(self):
        if not self.inbox:
            raise EOFError
        return self.inbox.pop(0)

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True
        self.alive = False

    def join(self, timeout=None):
        pass

    def die(self, code=1):
        self.alive = False
        self.exitcode = code


class FakeRecorder:
    def __init__(self, user, room_id, use_session):
        self.user, self.room_id, self.use_session = user, room_id, use_session
        self.alive = True
        self.exitcode = None
        self.stopped_now = False
        self.overdue = None
        self.terminated = False

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        pass

    def stop_recording_now(self):
        self.stopped_now = True

    def request_stop(self):
        pass

    def seconds_overdue(self, now):
        return self.overdue

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.alive = False

    def end(self, code=0):
        self.alive = False
        self.exitcode = code


@pytest.fixture
def env(tmp_path):
    wl = tmp_path / "users.txt"
    wl.write_text("alice 5\nbob 60\n")
    clock = Clock()
    watchers, recorders = [], []

    def spawn_watcher():
        w = FakeWatcher()
        watchers.append(w)
        return w

    def spawn_recorder(user, room_id, use_session):
        r = FakeRecorder(user, room_id, use_session)
        recorders.append(r)
        return r

    sup = WatcherSupervisor(
        watchlist_path=wl,
        spawn_watcher=spawn_watcher,
        spawn_recorder=spawn_recorder,
        stop_now_path=tmp_path / "stop-now.txt",
        health_path=tmp_path / "health.json",
        now=clock,
        wall=lambda: 1_800_000_000.0 + clock.t,
        jitter=lambda: 1.0,
    )

    class Env:
        pass

    e = Env()
    e.sup, e.clock, e.watchers, e.recorders, e.wl, e.tmp = (
        sup, clock, watchers, recorders, wl, tmp_path)
    e.health = lambda: json.loads((tmp_path / "health.json").read_text())

    def say(*msg):
        sup.handle_message(tuple(msg))
    e.say = say
    return e


def heartbeat(accounts=2, recording=0, blind=(), breaker=None, **kw):
    return ("heartbeat", {
        "accounts": accounts, "recording": recording, "ready": True,
        "blind": list(blind),
        "breaker": breaker or {"open": False, "open_for_s": None, "step": -1, "red": False},
        "tikrec_direct_for_s": 0.0, "calls_last_hour": 0, "refused_last_hour": 0,
        "late_max_s": {"urgent": 0.0, "hot": 0.0, "cold": 0.0}, **kw,
    })


# --- the watcher's life ------------------------------------------------------


def test_first_pass_starts_the_watcher_and_tells_it_who_records(env):
    env.sup.reconcile()
    assert len(env.watchers) == 1
    assert env.watchers[0].sent[0] == ("recording", [])


def test_a_new_watcher_hears_the_live_recorders_first(env):
    env.sup.reconcile()
    env.say("start", "alice", "42", False)
    env.watchers[0].die()
    env.clock.t += 60  # it ran a minute: an ordinary death, no back-off
    env.sup.reconcile()
    assert len(env.watchers) == 2
    assert env.watchers[1].sent[0] == ("recording", ["alice"])


def test_watcher_that_dies_at_start_up_is_held_back(env):
    env.sup.reconcile()
    env.watchers[0].die()
    env.clock.t += 1
    env.sup.reconcile()
    assert len(env.watchers) == 1  # 5 s back-off
    env.clock.t += 5
    env.sup.reconcile()
    assert len(env.watchers) == 2


def test_stale_heartbeat_ends_the_watcher_then_kills_it(env):
    env.sup.reconcile()
    w = env.watchers[0]
    env.say(*heartbeat())
    env.clock.t += env.sup.heartbeat_timeout_s + 1
    env.sup.reconcile()
    assert w.terminated and not w.killed
    env.sup.reconcile()
    assert w.killed
    env.sup.reconcile()
    assert len(env.watchers) == 2
    assert env.health()["watcher"]["hangs_total"] == 1


def test_fresh_heartbeats_keep_the_watcher(env):
    env.sup.reconcile()
    for _ in range(10):
        env.clock.t += 30
        env.say(*heartbeat())
        env.sup.reconcile()
    assert len(env.watchers) == 1 and not env.watchers[0].terminated


def test_red_after_n_restarts_in_an_hour_and_clear_after(env):
    """Owed item (a). Each restart resets the breaker's own red, so a crash
    loop shows nowhere else."""
    env.sup.reconcile()
    for i in range(env.sup.red_restarts):
        env.watchers[-1].die()
        env.clock.t += 60
        env.sup.reconcile()
    h = env.health()["watcher"]
    assert h["restarts_last_hour"] == env.sup.red_restarts
    assert "restarts" in h["red"]
    env.clock.t += 3600
    env.say(*heartbeat())
    env.sup.reconcile()
    assert "restarts" not in env.health()["watcher"]["red"]


def test_fewer_restarts_are_not_red(env):
    env.sup.reconcile()
    for i in range(env.sup.red_restarts - 1):
        env.watchers[-1].die()
        env.clock.t += 60
        env.sup.reconcile()
    env.say(*heartbeat())
    env.sup.reconcile()
    assert env.health()["watcher"]["red"] == []


# --- recorders ---------------------------------------------------------------


def test_start_spawns_one_recorder_and_ignores_a_second(env):
    env.sup.reconcile()
    env.say("start", "alice", "42", True)
    env.say("start", "alice", "42", True)
    assert [(r.user, r.room_id, r.use_session) for r in env.recorders] == [
        ("alice", "42", True)]


def test_start_for_an_account_not_on_the_watchlist_is_ignored(env):
    env.sup.reconcile()
    env.say("start", "mallory", "1", False)
    assert env.recorders == []


def test_ended_recorder_is_reported_to_the_watcher(env):
    env.sup.reconcile()
    env.say("start", "alice", "42", False)
    env.recorders[0].end(0)
    env.sup.reconcile()
    assert ("ended", "alice") in env.watchers[0].sent
    assert env.health()["deaths_total"] == 0


def test_crashed_recorder_counts_as_a_death(env):
    env.sup.reconcile()
    env.say("start", "alice", "42", False)
    env.recorders[0].end(1)
    env.sup.reconcile()
    assert ("ended", "alice") in env.watchers[0].sent
    assert env.health()["deaths_total"] == 1


def test_start_after_an_unreaped_end_sends_no_stale_ended(env):
    """The watcher marked @alice recording at its new Start; an "ended" for
    the old recorder would clear that and poll a live account."""
    env.sup.reconcile()
    env.say("start", "alice", "42", False)
    env.recorders[0].end(0)
    env.say("start", "alice", "43", False)
    env.sup.reconcile()
    assert len(env.recorders) == 2
    assert ("ended", "alice") not in env.watchers[0].sent


def test_any_failure_in_a_start_sends_ended(env):
    """Review 12-14: only a spawn failure answered "ended"; any earlier fault
    left the account "recording" in the watcher, never polled again."""
    env.sup.reconcile()

    def boom():
        raise RuntimeError("disk")

    env.sup._read_desired = boom
    env.say("start", "alice", "42", False)
    assert env.recorders == []
    assert ("ended", "alice") in env.watchers[0].sent


def test_watchlist_with_a_bad_byte_is_no_instruction(env):
    """A UnicodeDecodeError is a ValueError, which the base reader does not
    catch: the start was lost and the pass raised."""
    env.sup.reconcile()
    env.wl.write_bytes(b"alice 5\n\xff\n")
    env.say("start", "alice", "42", False)
    assert [r.user for r in env.recorders] == ["alice"]
    env.sup.reconcile()  # no raise
    assert env.health()["watched"] == 2  # the last good read


def test_a_failing_message_does_not_stop_reading_the_watcher(env):
    env.sup.reconcile()
    w = env.watchers[0]

    def boom(msg):
        raise OSError("handler fault")

    env.sup.handle_message = boom
    w.inbox.append(heartbeat())
    env.sup.drain(0)
    assert env.sup._eof is False


def test_removed_account_keeps_recording_to_the_end(env):
    env.sup.reconcile()
    env.say("start", "alice", "42", False)
    env.wl.write_text("bob 60\n")
    env.sup.reconcile()
    assert env.recorders[0].alive and not env.recorders[0].stopped_now


def test_stop_now_ends_the_recording(env):
    env.sup.reconcile()
    env.say("start", "alice", "42", False)
    (env.tmp / "stop-now.txt").write_text("alice\nnobody\n")
    env.sup.reconcile()
    assert env.recorders[0].stopped_now
    assert not (env.tmp / "stop-now.txt").exists()


def test_stuck_recorder_is_ended_and_not_counted_a_death(env):
    env.sup.reconcile()
    env.say("start", "alice", "42", False)
    env.recorders[0].overdue = 30
    env.sup.reconcile()
    assert env.recorders[0].terminated
    env.recorders[0].end(-15)
    env.sup.reconcile()
    h = env.health()
    assert h["stuck_total"] == 1 and h["deaths_total"] == 0
    assert ("ended", "alice") in env.watchers[0].sent


def test_reload_is_passed_to_the_watcher(env):
    env.sup.reconcile()
    env.sup.request_reload()
    assert ("reload",) in env.watchers[0].sent


# --- the health file ---------------------------------------------------------


OLD_FIELDS = {"ts", "watched", "monitors_alive", "respawns_total", "deaths_total",
              "backing_off", "queued", "stuck_total", "stuck_recent", "blind"}


def test_health_keeps_every_old_field(env):
    env.sup.reconcile()
    env.say(*heartbeat())
    env.sup.reconcile()
    h = env.health()
    assert OLD_FIELDS <= set(h)
    assert h["mode"] == "watcher"
    assert h["watched"] == 2 and h["monitors_alive"] == 2


def test_monitors_alive_is_zero_without_a_fresh_heartbeat(env):
    env.sup.reconcile()
    env.say(*heartbeat())
    env.clock.t += env.sup.heartbeat_timeout_s + 1
    env.sup.reconcile()
    h = env.health()
    assert h["monitors_alive"] == 0
    assert "down" in h["watcher"]["red"]


def test_a_watcher_that_never_got_ready_is_not_green(env):
    """/verify 2(a): a watcher that never heard "recording" polls nothing but
    still heartbeats; counting its accounts would look exactly like healthy."""
    env.sup.reconcile()
    env.say(*heartbeat(ready=False))
    env.sup.reconcile()
    h = env.health()
    assert h["monitors_alive"] == 0
    assert "not_ready" not in h["watcher"]["red"]  # start-up takes a moment
    env.clock.t += 61
    env.say(*heartbeat(ready=False))
    env.sup.reconcile()
    assert "not_ready" in env.health()["watcher"]["red"]


def test_watching_names_come_from_a_ready_fresh_heartbeat_only(env):
    """The names are what tiktak compares with the DB: the same rule as
    monitors_alive, or a stale or not-ready watcher reads as covering them."""
    env.sup.reconcile()
    env.say(*heartbeat(watching=["alice", "bob"]))
    env.sup.reconcile()
    h = env.health()
    assert h["watching"] == ["alice", "bob"]
    assert "watching" not in h["watcher"]["heartbeat"]  # one copy in the file
    env.say(*heartbeat(ready=False, watching=["alice", "bob"]))
    env.sup.reconcile()
    assert env.health()["watching"] == []
    env.say(*heartbeat(watching=["alice", "bob"]))
    env.clock.t += env.sup.heartbeat_timeout_s + 1
    env.sup.reconcile()
    assert env.health()["watching"] == []


def test_watching_is_none_from_a_watcher_that_sends_no_names(env):
    """An older watcher sends only the count: unknown, never an empty list
    (an empty list would name nobody as covered: every account a gap)."""
    env.sup.reconcile()
    env.say(*heartbeat())
    env.sup.reconcile()
    assert env.health()["watching"] is None


def test_blind_list_comes_from_the_heartbeat(env):
    env.sup.reconcile()
    b = [{"user": "bob", "polls": 4, "since": 1.0, "reason": "waf"}]
    env.say(*heartbeat(blind=b))
    env.sup.reconcile()
    assert env.health()["blind"] == b


def test_breaker_red_shows_while_open_and_clears(env):
    env.sup.reconcile()
    env.say(*heartbeat(breaker={"open": True, "open_for_s": 3700.0, "step": 3, "red": True}))
    env.sup.reconcile()
    assert "breaker" in env.health()["watcher"]["red"]
    env.say(*heartbeat())
    env.sup.reconcile()
    assert env.health()["watcher"]["red"] == []


def test_health_lists_live_recorders(env):
    env.sup.reconcile()
    env.say("start", "bob", "7", False)
    env.sup.reconcile()
    assert env.health()["recorders"] == ["bob"]


# --- a real process ----------------------------------------------------------


def _live_alice(account, kind, use_session):
    if account == "alice":
        return ("room", True, "42")
    return ("no_room", False, None)


def _watcher_main(conn, wl, bp):
    from core.watcher import Watcher
    from core.watcher_core import Params

    Watcher(params=Params(pacer=False), conn=conn, look_up=_live_alice,
            watchlist_path=wl, breaker_path=bp, default_interval_min=5).run()


def test_real_watcher_process_round_trip(tmp_path):
    """The pipe and the start-up order across a real process boundary: the
    watcher finds @alice live, the supervisor starts one recorder; the watcher
    is killed and restarted, hears "alice is recording", and asks no second
    recorder."""
    wl = tmp_path / "users.txt"
    wl.write_text("alice 5\nbob 5\n")
    bp = tmp_path / "breaker.json"
    recorders = []
    sup = WatcherSupervisor(
        watchlist_path=wl,
        spawn_watcher=lambda: ProcessWatcher.start(_watcher_main, (str(wl), str(bp))),
        spawn_recorder=lambda u, r, s: recorders.append(FakeRecorder(u, r, s)) or recorders[-1],
        health_path=tmp_path / "health.json",
        fast_exit_seconds=0,
    )

    def run_for(seconds, until=lambda: False):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            sup.reconcile()
            sup.drain(0.1)

    try:
        run_for(30, lambda: recorders)
        assert [(r.user, r.room_id) for r in recorders] == [("alice", "42")]
        first = sup.watcher
        first.proc.kill()
        run_for(30, lambda: sup.watcher is not first and sup.watcher is not None
                and (sup.last_heartbeat() or {}).get("recording") == 1)
        assert sup.watcher is not first
        run_for(2)
        assert len(recorders) == 1
        assert sup.last_heartbeat()["recording"] == 1
    finally:
        sup.stop_all()
