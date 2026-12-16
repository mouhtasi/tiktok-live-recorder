"""
tiktak §150 Plan A, build step 3: the watcher process.

One process asks TikTok whether each watched account is live, in place of one
monitor process per account. `core/watcher_core.py` makes every decision; this
module gives it a body:

* **one core thread** — reads the inbox, steps the core, sends the heartbeat.
  Nothing else touches the core, so it needs no lock;
* **a pool of worker threads** (`Params.workers`) that only make the HTTP
  calls and put the answers in the inbox;
* **a pipe reader thread** — the supervisor's messages into the same inbox.

The pipe to the supervisor carries, out: `("start", user, room_id,
use_session)` and `("heartbeat", {...})`; in: `("recording", [users])` once at
start (rule 8), `("ended", user)` when a recorder exits, `("reload",)` on
SIGHUP. The supervisor owns every recorder, so a watcher restart cuts no live.

🚨 Why a process and not a thread of the supervisor: a hung thread cannot be
killed, a process can. A call that outlives `flight_limit_s` ends this process
(exit 70) and the supervisor starts a new one; the saved breaker and rule 8
keep the restart from bursting.
"""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from core.supervisor import read_watchlist_entries
from core.watcher_core import (
    OUTCOMES,
    Answer,
    Call,
    Core,
    Params,
    RecorderEnded,
    Recording,
    SaveBreaker,
    Start,
    Tick,
    Warn,
    Watchlist,
)
from utils.custom_exceptions import TikRecUnavailableError, UserLiveError
from utils.enums import TikTokError
from utils.logger_manager import logger

# --- the saved breaker --------------------------------------------------------


def save_breaker(path, paused_until, step, *, now, wall) -> None:
    """Write the breaker as wall-clock time: temp → fsync → os.replace.

    A monotonic value means nothing after a restart, so only wall-clock time
    goes in the file. The replace is atomic, so a crash mid-write leaves the
    old file, never a torn one.
    """
    payload = {
        "v": 1,
        "paused_until_wall": None if paused_until is None else wall + (paused_until - now),
        "step": int(step),
        "written_at": wall,
    }
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_breaker(path, *, now, wall, pause_s):
    """The saved breaker as `(paused_until on this clock, step)`, or None if
    it was closed or never saved.

    🚨 A file that exists but cannot be read loads as OPEN at step 0, never as
    closed: "no ban" is the one reading that can send a burst into a block.
    The cost is one short pause and a probe. The core caps the pause at its
    ceiling, so a far-future or clock-jumped value cannot freeze the watcher.
    """
    path = Path(path)
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    except OSError as e:
        logger.warning(f"[!] Could not read the saved breaker {path} ({e}) — starting with one pause")
        return (now + pause_s, 0)
    try:
        data = json.loads(text)
        until = data["paused_until_wall"]
        step = int(data["step"])
        if until is None:
            return None
        until = float(until)
        if not math.isfinite(until):
            raise ValueError(f"paused_until_wall {until}")
    except (ValueError, KeyError, TypeError, OverflowError) as e:
        # OverflowError: json reads 1e400 as inf, and int(inf) raises it
        # (review 12-14); out of start() it crashed every restart.
        logger.warning(f"[!] The saved breaker {path} is garbled ({e!r}) — starting with one pause")
        return (now + pause_s, 0)
    return (now + (until - wall), step)


# --- one lookup ---------------------------------------------------------------


def look_up(api, account, kind):
    """One liveness check → `(outcome, live, room_id)` for the core's Answer.

    `kind` "direct" asks TikTok's api-live endpoint unsigned; "signed" and
    "session" go through tikrec's signature (the caller chose the client:
    the owner's session or not). Then, for a room id, room/info (never
    refused, not paced) says whether it broadcasts, and for a live room the
    stream lookup tells a login wall (§100, §140) from a live to record.

    A "Please wait" page is the IP-wide block: "refused", the breaker's input.
    A live room whose stream URL cannot be had is still "live": the recorder
    retries and exits, as the monitor did, and the watcher rechecks in 2 min.
    """
    try:
        if kind == "direct":
            room = api._direct_get_room_id_from_user(account)
        else:
            room = api._signed_get_room_id_from_user(account)
    except TikRecUnavailableError:
        return ("tikrec_fail", False, None)
    except UserLiveError as e:
        if e.args and e.args[0] is TikTokError.WAF_BLOCKED:
            return ("refused", False, None)
        return ("error", False, None)
    except Exception:
        return ("error", False, None)
    if not room:
        return ("no_room", False, None)
    room = str(room)
    try:
        alive = api.is_room_alive(room)
    except Exception:
        return ("error", False, None)
    if not alive:
        return ("room", False, room)
    try:
        api.get_live_url(room, user=account)
    except UserLiveError as e:
        if e.args and e.args[0] is TikTokError.LIVE_RESTRICTION:
            return ("login_wall", False, room)
        # Private account and the like: nothing a recorder could do either.
        return ("room", False, room)
    except Exception:
        pass
    return ("room", True, room)


class LiveLookup:
    """The real `look_up` for the worker threads: today's TikTokAPI, one
    anonymous client per thread (kept, for its connection pool), and a fresh
    session client per call that needs the owner's session (the cookies file
    is re-read each time: gallery-dl rewrites it)."""

    def __init__(self, *, proxy, cookies, events_file, session_cookies_path):
        self.proxy = proxy
        self.cookies = cookies
        self.events_file = events_file
        self.session_cookies_path = session_cookies_path
        self._local = threading.local()

    def _client(self, account, use_session):
        from core.tiktok_api import TikTokAPI
        from utils.utils import read_session_cookies

        if use_session:
            session = read_session_cookies(self.session_cookies_path)
            if session:
                cookies = dict(self.cookies or {})
                cookies.update(session)
                return TikTokAPI(proxy=self.proxy, cookies=cookies,
                                 events_file=self.events_file, user=account)
            logger.warning(
                f"[!] @{account} needs the owner's session, but "
                f"{self.session_cookies_path!r} has no TikTok cookies — asking anonymously"
            )
        api = getattr(self._local, "api", None)
        if api is None:
            api = self._local.api = TikTokAPI(
                proxy=self.proxy, cookies=self.cookies,
                events_file=self.events_file, user=account,
            )
        api._user = account  # request_log names the account of each call (§62)
        return api

    def __call__(self, account, kind, use_session):
        return look_up(self._client(account, use_session), account, kind)


# --- the process --------------------------------------------------------------

# Heartbeat reasons for an account's run of answers that were not clean; the
# same names as the monitors' (core/supervisor.BLIND_REASONS), so tiktak's
# status page reads both shapes alike.
_REASON = {"refused": "waf", "login_wall": "login_required",
           "error": "error", "tikrec_fail": "error"}

HOUR_S = 3600.0


class Watcher:
    HEARTBEAT_S = 5.0
    WATCHLIST_S = 5.0
    # Longer than any one lookup can take under the §149 time limits (tikrec
    # 15 s, api-live and room/info 30 s each, the live page 50 s).
    FLIGHT_LIMIT_S = 300.0
    STUCK_EXIT_CODE = 70

    def __init__(self, *, params: Params, conn, look_up, watchlist_path, breaker_path,
                 default_interval_min, heartbeat_s=HEARTBEAT_S, watchlist_s=WATCHLIST_S,
                 flight_limit_s=FLIGHT_LIMIT_S, clock=time.monotonic, wall=time.time,
                 exit_fn=os._exit):
        self.p = params
        self.conn = conn
        self.look_up = look_up
        # 🚨 Resolved here and injected by tests: tallarch's tests once wrote
        # the real state file, and a stray latched breaker stopped its scraper.
        self.watchlist_path = Path(watchlist_path)
        self.breaker_path = Path(breaker_path)
        self.default_interval_s = float(default_interval_min) * 60
        self.heartbeat_s = heartbeat_s
        self.watchlist_s = watchlist_s
        self.flight_limit_s = flight_limit_s
        self.clock = clock
        self.wall = wall
        self.exit_fn = exit_fn

        self.inbox: queue.Queue = queue.Queue()
        self.core: Core | None = None
        self.pool: ThreadPoolExecutor | None = None
        self.closed = False
        self._exiting = False
        self.flights: dict[int, tuple[Call, float]] = {}
        self.streak: dict[str, list] = {}  # account -> [answers not clean, reason]
        self.history: deque = deque()  # (t, class, lateness) per call, last hour
        self.refusals: deque = deque()  # t per refused answer, last hour
        self._roster = None  # the last watch-list applied: (accounts, cookies)
        self._roster_failing = False
        self._pending_recording = None
        self.next_heartbeat = 0.0
        self.next_watchlist = 0.0

    # -- life --

    def start(self) -> None:
        now = self.clock()
        saved = load_breaker(self.breaker_path, now=now, wall=self.wall(),
                             pause_s=self.p.pause_s)
        self.core = Core(self.p, now, saved)
        if saved is not None:
            logger.warning(
                f"[!] The breaker was saved open (step {saved[1]}): the first "
                "api-live call after the pause is a probe"
            )
        self.pool = ThreadPoolExecutor(max_workers=self.p.workers,
                                       thread_name_prefix="watch-worker")
        threading.Thread(target=self._read_pipe, name="watch-pipe", daemon=True).start()
        self._read_watchlist(now)
        self.next_heartbeat = now
        logger.info(f"Watcher started: {len(self.core.acc)} accounts, waiting for the "
                    "supervisor's list of live recorders")

    def run(self) -> None:
        self.start()
        try:
            while self.pump(1.0):
                pass
        finally:
            logger.info("Watcher stopping")
            self.pool.shutdown(wait=False, cancel_futures=True)

    def pump(self, max_wait: float) -> bool:
        """One turn: wait for an event or the next due time, handle it, tick.
        False once the supervisor's pipe has closed."""
        if self.closed:
            return False
        now = self.clock()
        due = min(self.next_heartbeat, self.next_watchlist)
        wake = self.core.next_wake(now)
        if wake is not None:
            due = min(due, wake)
        try:
            self._handle(self.inbox.get(timeout=max(0.0, min(max_wait, due - now))))
            while True:
                self._handle(self.inbox.get_nowait())
        except queue.Empty:
            pass
        if self.closed:
            return False
        now = self.clock()
        if now >= self.next_watchlist:
            self._read_watchlist(now)
        self._do(self.core.step(now, Tick()), now)
        self._check_flights(now)
        if now >= self.next_heartbeat:
            self.next_heartbeat = now + self.heartbeat_s
            self._send(("heartbeat", self.heartbeat(now)))
        return not self.closed

    # -- inputs --

    def _read_pipe(self) -> None:
        while True:
            try:
                msg = self.conn.recv()
            except (EOFError, OSError):
                self.inbox.put(("eof",))
                return
            self.inbox.put(("sup", msg))

    def _handle(self, item) -> None:
        now = self.clock()
        if item[0] == "eof":
            logger.warning("[!] The supervisor's pipe closed — the watcher ends")
            self.closed = True
        elif item[0] == "answer":
            self._on_answer(now, item[1], item[2])
        elif item[0] == "sup":
            self._on_supervisor(now, item[1])

    def _on_supervisor(self, now, msg) -> None:
        what = msg[0] if msg else None
        if what == "recording":
            names = frozenset(msg[1])
            if self._roster is None:
                # Rule 8 needs the accounts first: Recording marks only names
                # the core knows.
                self._pending_recording = names
            else:
                self.core.step(now, Recording(names))
                self.next_heartbeat = now  # say "ready" now, not in 5 s
                logger.info(f"Supervisor: {len(names)} recorders running; polling starts")
        elif what == "ended":
            if self._pending_recording is not None:
                # Before the first watch-list the core knows no account and
                # would drop this; the pending list must lose the name instead,
                # or it is applied later and the account stays "recording"
                # for good (review 12-14).
                self._pending_recording = self._pending_recording - {msg[1]}
            self._do(self.core.step(now, RecorderEnded(msg[1])), now)
        elif what == "reload":
            self._read_watchlist(now)
        else:
            logger.warning(f"[!] Unknown message from the supervisor: {msg!r}")

    def _read_watchlist(self, now) -> None:
        self.next_watchlist = now + self.watchlist_s
        try:
            entries = read_watchlist_entries(self.watchlist_path)
        except (OSError, ValueError) as e:
            # No instruction: keep the accounts (the supervisor's rule for a
            # missing file). Said once per run of failures, not every 5 s.
            if not self._roster_failing:
                logger.warning(f"[!] Watch-list {self.watchlist_path} unreadable ({e}) — "
                               "keeping the current accounts")
            self._roster_failing = True
            return
        self._roster_failing = False
        accounts = {e.username: float(e.interval_min) * 60 if e.interval_min
                    else self.default_interval_s for e in entries}
        cookies = frozenset(e.username for e in entries if e.session)
        if (accounts, cookies) == self._roster:
            return
        first = self._roster is None
        self._roster = (accounts, cookies)
        self.core.step(now, Watchlist(accounts, cookies))
        logger.info(f"Watch-list: {len(accounts)} accounts, {len(cookies)} with the session")
        if first and self._pending_recording is not None:
            self.core.step(now, Recording(self._pending_recording))
            self.next_heartbeat = now
            logger.info(f"Supervisor: {len(self._pending_recording)} recorders running; "
                        "polling starts")
            self._pending_recording = None

    def _on_answer(self, now, ans: Answer, call: Call) -> None:
        self.flights.pop(ans.call_id, None)
        if ans.outcome == "refused":
            self.refusals.append(now)
        if ans.outcome in ("room", "no_room"):
            self.streak.pop(call.account, None)
        else:
            s = self.streak.setdefault(call.account, [0, None])
            s[0] += 1
            s[1] = _REASON.get(ans.outcome, "no_answer")
        self._do(self.core.step(now, ans), now)

    # -- outputs --

    def _do(self, actions, now) -> None:
        for a in actions:
            if isinstance(a, Call):
                self._submit(a, now)
            elif isinstance(a, Start):
                logger.info(f"@{a.account} is live (room {a.room_id}) — asking for a recorder"
                            f"{' with the session' if a.use_session else ''}")
                self._send(("start", a.account, a.room_id, a.use_session))
            elif isinstance(a, Warn):
                logger.warning(f"[!] Watcher {a.code}: {a.text}")
            elif isinstance(a, SaveBreaker):
                try:
                    save_breaker(self.breaker_path, a.paused_until, a.step,
                                 now=now, wall=self.wall())
                except OSError as e:
                    logger.error(f"[!] Could not save the breaker to {self.breaker_path}: {e}")

    def _submit(self, call: Call, now) -> None:
        acct = self.core.acc.get(call.account)
        if call.urgent:
            cls = "urgent"
        else:
            cls = "hot" if acct is not None and self.core.is_hot(acct) else "cold"
        self.flights[call.call_id] = (call, now)
        self.history.append((now, cls, max(0.0, now - call.due)))
        use_session = call.kind == "session" or call.account in self.core.cookies
        self.pool.submit(self._work, call, use_session)

    def _work(self, call: Call, use_session: bool) -> None:
        """Runs in a worker thread: the HTTP calls only, never the core."""
        try:
            outcome, live, room = self.look_up(call.account, call.kind, use_session)
            if outcome not in OUTCOMES:
                raise ValueError(f"lookup gave outcome {outcome!r}")
        except Exception as e:
            logger.error(f"[!] Lookup for @{call.account} failed: {e!r}")
            outcome, live, room = "error", False, None
        self.inbox.put(("answer", Answer(call.call_id, outcome, bool(live), room), call))

    def _send(self, msg) -> None:
        try:
            self.conn.send(msg)
        except (OSError, ValueError) as e:
            logger.warning(f"[!] Could not reach the supervisor ({e!r}) — the watcher ends")
            self.closed = True

    def _check_flights(self, now) -> None:
        if not self.flights or self._exiting:
            return
        call, emitted = min(self.flights.values(), key=lambda f: f[1])
        if now - emitted > self.flight_limit_s:
            logger.error(
                f"[!] The call for @{call.account} has run {now - emitted:.0f} s "
                f"(limit {self.flight_limit_s:.0f} s): a hung thread cannot be "
                "ended, so the watcher exits and the supervisor starts a new one"
            )
            self._exiting = True
            self.exit_fn(self.STUCK_EXIT_CODE)

    # -- telemetry --

    def heartbeat(self, now=None) -> dict:
        """The supervisor's view of the watcher, for the health file.

        Red is a state read from the breaker as it is now (owed item (b)), not
        a one-off page: the next heartbeat after a close says "not red", and a
        restart cannot leave a red without its end.
        """
        now = self.clock() if now is None else now
        while self.history and self.history[0][0] < now - HOUR_S:
            self.history.popleft()
        while self.refusals and self.refusals[0] < now - HOUR_S:
            self.refusals.popleft()
        core = self.core
        wall = self.wall()
        paused, step = core.breaker_state()
        open_for = now - core.open_since if paused is not None else None
        blind = []
        for name in core.blind(now):
            a = core.acc[name]
            since = a.last_clean if a.last_clean is not None else a.added_at
            polls, reason = self.streak.get(name, [0, None])
            blind.append({"user": name, "polls": polls,
                          "since": round(wall - (now - since), 1),
                          "reason": reason or "no_answer"})
        late = {"urgent": 0.0, "hot": 0.0, "cold": 0.0}
        for _t, cls, lateness in self.history:
            late[cls] = max(late[cls], lateness)
        return {
            "ts": wall,
            "pid": os.getpid(),
            "accounts": len(core.acc),
            # tiktak §150: the names, not only the count. tiktak compares them
            # with its DB; at 202 of 202 a count cannot tell that one account
            # left and another came in unpolled. Recording ones included: the
            # watcher still holds them, and rechecks them when the recorder ends.
            "watching": sorted(core.acc),
            "recording": sum(1 for a in core.acc.values() if a.recording),
            "ready": core.ready,
            "blind": sorted(blind, key=lambda b: b["since"]),
            "breaker": {
                "open": paused is not None,
                "open_for_s": None if open_for is None else round(open_for, 1),
                "step": step,
                "red": open_for is not None and open_for >= self.p.red_after_s,
            },
            "tikrec_direct_for_s": round(max(0.0, core.direct_until - now), 1),
            "calls_last_hour": len(self.history),
            "refused_last_hour": len(self.refusals),
            "late_max_s": {k: round(v, 1) for k, v in late.items()},
            "in_flight": len(self.flights),
        }
