"""
tiktak §150 Plan A: the watcher's core — every liveness decision, as pure code.

One process asks TikTok whether each watched account is live (Plan A replaces
the 202 monitor processes, each of which asked on its own). This module is that
process's brain: `Core.step(now, event) -> [actions]`. It holds no clock, no
thread and no socket. The simulator (`sim/simulate_watcher.py`) drives it with
replayed time; the real watcher (build step 3) drives it from one thread, with
4 worker threads making the HTTP calls it asks for. The same code decides in
both, so the parameters the simulator picks are the ones prod runs.

The eight rules (tiktak `docs/recorder-liveness.md` §150, "The plan"):

1. Due = last attempt + interval. A refused call (an IP-wide block) keeps its
   old due time, so the account goes first after the pause. A refused *probe*
   waits its interval instead if another account is due: TikTok also refuses
   single accounts, and one at the front of the queue was every probe, so the
   breaker never closed (prod 12-22, 30 h). Any other failure: the normal
   interval. Lateness runs from the last *attempt*, not the last
   clean answer: an always-failing account would otherwise hog the queue.
2. Order: class (urgent, hot, cold), then the most overdue. EDF inside a
   class; fixed priority between classes, so overload makes cold late, never
   hot.
3. Pacer: at most one `api-live` call per `pacer_s`. Too much work makes
   accounts late; nothing is skipped.
4. Breaker: a refusal pauses every `api-live` call for `pause_s`; the next call
   is a probe. A refused probe doubles the pause up to `ceiling_s`; a clean
   answer closes it. Red (a Warn) after `red_after_s` open. No latch. Only the
   probe's refusal doubles: up to `workers - 1` other calls are in flight when
   it opens, and their refusals are the same block.
5. tikrec breaker: a tikrec (signer) failure, or `lost_trigger` room ids the
   signer missed and a direct lookup found within `lost_window_s`, sends every
   lookup direct for `tikrec_direct_s`, with a Warn (§30).
6. The cut: after a signed "no room id", a direct lookup only if the account's
   previous answer had one.
7. Urgent class: the recheck `recheck_s` after a recorder ends; the login-wall
   retry with the owner's session (fleet cap `session_cap` per
   `session_window_s`; `session_strikes` fruitless → rest `session_rest_s`);
   the direct lookup of rule 6.
8. Start: sleep one pacer interval; obey the saved breaker (capped at the
   ceiling, so a clock jump or a torn far-future value cannot freeze the
   watcher); poll nothing until the supervisor says who is recording; then
   everything is due, hot first.

Times are the caller's clock in seconds. The real watcher passes monotonic
time and converts `SaveBreaker.paused_until` to wall-clock itself: a file
holds only wall-clock values.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from itertools import count

# --- parameters ------------------------------------------------------------

# 🚨 The breaker's step stops here (review 12-14): `pause_s * 2 ** step`
# overflows a float at 1024 (~17 h of refused probes at a 60 s ceiling), and
# the saved step carried the crash into every restart. 2**30 is far past any
# ceiling, so the cap changes no pause.
STEP_MAX = 30


@dataclass(frozen=True)
class Params:
    pacer_s: float = 2.5
    pause_s: float = 10.0  # sim 12-13: 30 s outlasts the median 23 s block
    ceiling_s: float = 60.0  # sim 12-13: longest real block 106 s; 600 s made hot 26 min late
    red_after_s: float = 3600.0
    tikrec_direct_s: float = 600.0
    lost_trigger: int = 3
    lost_window_s: float = 3600.0
    recheck_s: float = 120.0
    session_cap: int = 6
    session_window_s: float = 600.0
    session_strikes: int = 3
    session_rest_s: float = 3600.0
    workers: int = 4
    hot_max_s: float = 300.0  # an interval this short or shorter is "hot"
    blind_after: float = 3.0  # intervals with no clean answer → blind
    # Switches, each tested ABAB against itself off (experiments 2 and 3).
    pacer: bool = True
    breaker: bool = True
    cut: bool = True


# --- events (in) -----------------------------------------------------------


@dataclass(frozen=True)
class Tick:
    pass


@dataclass(frozen=True)
class Watchlist:
    accounts: dict  # name -> interval in seconds
    cookies: frozenset = frozenset()  # accounts whose recorder uses the session


@dataclass(frozen=True)
class Recording:
    """The supervisor's answer at start: accounts with a recorder running."""
    accounts: frozenset


@dataclass(frozen=True)
class RecorderEnded:
    account: str


OUTCOMES = ("room", "no_room", "refused", "error", "tikrec_fail", "login_wall")


@dataclass(frozen=True)
class Answer:
    call_id: int
    outcome: str  # one of OUTCOMES
    live: bool = False  # with "room": the room is broadcasting now
    room_id: str | None = None


# --- actions (out) ---------------------------------------------------------


@dataclass(frozen=True)
class Call:
    call_id: int
    account: str
    kind: str  # "signed" | "direct" | "session"
    probe: bool = False
    urgent: bool = False
    due: float = 0.0  # when it was due; emit time - due = lateness


@dataclass(frozen=True)
class Start:
    account: str
    room_id: str | None
    use_session: bool


@dataclass(frozen=True)
class Warn:
    code: str  # breaker_red | breaker_closed | tikrec_direct
    text: str


@dataclass(frozen=True)
class SaveBreaker:
    paused_until: float | None  # None = closed
    step: int


# --- state -----------------------------------------------------------------


@dataclass
class _Acct:
    interval: float
    ordinal: int
    added_at: float
    last_clean: float | None = None
    prev_room: bool = False
    recording: bool = False
    in_flight: bool = False
    version: int = 0
    urgent: str | None = None  # pending urgent kind: recheck | direct | session
    strikes: int = 0
    rest_until: float = float("-inf")
    due: float = 0.0  # the live regular entry's due time


@dataclass
class _Flight:
    account: str
    kind: str
    task: str  # regular | recheck | direct | after_fail | session
    probe: bool
    due: float
    emitted: float
    # The account object the call was made for: an account removed and added
    # back while the call is out is a new object, and the old answer must
    # not touch it (it would clear the new call's flight).
    acct: _Acct | None = None


class Core:
    def __init__(self, params: Params, now: float, saved_breaker=None):
        self.p = params
        self.acc: dict[str, _Acct] = {}
        self.cookies: frozenset = frozenset()
        self.ready = False
        self.next_call_at = now + params.pacer_s
        self.regular = {"hot": [], "cold": []}  # (due, ordinal, name, version)
        self.urgent: list = []  # (due, ordinal, name, task)
        self.flights: dict[int, _Flight] = {}
        self.ids = count(1)
        self.ordinals = count()
        # One counter for every account's heap-entry version, so an account
        # removed and added back never revives its old entries.
        self.versions = count(1)
        # breaker (rule 4)
        self.paused_until: float | None = None
        self.step_n = -1
        self.open_since = 0.0
        self.probe_out = False
        self.red_warned = False
        # Rule 8, the saved breaker: an open breaker stays open across a
        # restart, with its step, and the first call is a probe. The pause is
        # capped at the ceiling (a clock jump or a torn far-future value must
        # not freeze the watcher) and is never in the past. Keeping the step
        # even when the pause ended while the watcher was down is deliberate
        # (review round 5): dropping it let a fast crash loop send a refused
        # call per restart that never doubled; keeping it costs at most one
        # ceiling-length pause for a new block after a long stop.
        # Red counts within one process only (open_since = now): rounds 1-4
        # tried to carry it across restarts and each try made new false or
        # lost pages. A crash loop is the supervisor's alarm, "red after N
        # restarts an hour" (step 3; tiktak §150).
        if saved_breaker is not None and saved_breaker[0] is not None:
            until, step = saved_breaker[:2]
            self.paused_until = max(now, min(until, now + params.ceiling_s))
            self.step_n = max(0, min(int(step), STEP_MAX))
            self.open_since = now
        # tikrec breaker (rule 5)
        self.direct_until = float("-inf")
        self.lost: deque = deque()
        # session retries (rule 7)
        self.sessions: deque = deque()

    # -- queries --

    def is_hot(self, a: _Acct) -> bool:
        return a.interval <= self.p.hot_max_s

    def blind(self, now: float) -> list[str]:
        out = []
        for name, a in self.acc.items():
            if a.recording:
                continue
            since = a.last_clean if a.last_clean is not None else a.added_at
            if now - since > self.p.blind_after * a.interval:
                out.append(name)
        return sorted(out)

    def breaker_state(self):
        return self.paused_until, self.step_n

    def next_wake(self, now: float) -> float | None:
        """The earliest time a Tick can emit a call; None = wait for an event."""
        if not self.ready or self.probe_out or len(self.flights) >= self.p.workers:
            return None
        due = self._earliest_due()
        if due is None:
            return None
        t = max(due, self.next_call_at if self.p.pacer else now, now)
        if self.paused_until is not None:
            t = max(t, self.paused_until)
        return t

    # -- the step --

    def step(self, now: float, ev) -> list:
        if isinstance(ev, Tick):
            return self._tick(now)
        if isinstance(ev, Answer):
            return self._answer(now, ev)
        if isinstance(ev, Watchlist):
            self._watchlist(now, ev)
            return []
        if isinstance(ev, Recording):
            for name in ev.accounts:
                if name in self.acc:
                    self.acc[name].recording = True
                    self.acc[name].version = next(self.versions)
            self.ready = True
            return []
        if isinstance(ev, RecorderEnded):
            a = self.acc.get(ev.account)
            if a is not None and a.recording:
                a.recording = False
                # blind() counts from here: the recording was not blindness
                a.last_clean = now
                self._push_regular(ev.account, now + a.interval)
                self._push_urgent(ev.account, now + self.p.recheck_s, "recheck")
            return []
        raise TypeError(f"unknown event {ev!r}")

    # -- events --

    def _watchlist(self, now, ev: Watchlist):
        self.cookies = frozenset(ev.cookies)
        for name in list(self.acc):
            if name not in ev.accounts:
                del self.acc[name]  # heap entries die by lookup
        for name, interval in ev.accounts.items():
            a = self.acc.get(name)
            if a is None:
                self.acc[name] = _Acct(float(interval), next(self.ordinals), now)
                self._push_regular(name, now)
            elif a.interval != interval:
                old = a.interval
                a.interval = float(interval)
                if not a.in_flight and not a.recording:
                    # due = last attempt + the new interval
                    self._push_regular(name, a.due - old + a.interval)

    def _tick(self, now) -> list:
        out = []
        if not self.ready:
            return out
        if (self.paused_until is not None and not self.red_warned
                and now - self.open_since >= self.p.red_after_s):
            self.red_warned = True
            out.append(Warn("breaker_red",
                            f"api-live paused for {now - self.open_since:.0f} s"))
        while True:
            if len(self.flights) >= self.p.workers or self.probe_out:
                return out
            if self.p.pacer and now < self.next_call_at:
                return out
            probe = False
            if self.paused_until is not None:
                if now < self.paused_until:
                    return out
                probe = True
            task = self._pick(now)
            if task is None:
                return out
            name, kind_task, due = task
            a = self.acc[name]
            a.in_flight = True
            a.version = next(self.versions)
            if kind_task == "session":
                kind = "session"
            elif kind_task in ("direct", "after_fail") or now < self.direct_until:
                kind = "direct"
            else:
                kind = "signed"
            cid = next(self.ids)
            self.flights[cid] = _Flight(name, kind, kind_task, probe, due, now, a)
            self.next_call_at = now + self.p.pacer_s
            self.probe_out = probe
            out.append(Call(cid, name, kind, probe, kind_task != "regular", due))
            if self.p.pacer:
                return out

    def _answer(self, now, ev: Answer) -> list:
        # Validate before the flight is popped: a popped flight with no
        # answer applied leaves its account in flight for good, and a probe's
        # leaves every call stopped.
        o = ev.outcome
        if o not in OUTCOMES:
            raise ValueError(f"unknown outcome {o!r}")
        f = self.flights.pop(ev.call_id, None)
        if f is None:
            return []
        out = []
        # rule 4, the breaker
        if f.probe:
            self.probe_out = False
        if o == "refused" and self.p.breaker:
            if f.probe:
                self.step_n = min(self.step_n + 1, STEP_MAX)
                pause = min(self.p.pause_s * 2 ** self.step_n, self.p.ceiling_s)
                self.paused_until = now + pause
                out.append(SaveBreaker(self.paused_until, self.step_n))
            elif self.paused_until is None:
                self.step_n = 0
                self.paused_until = now + self.p.pause_s
                self.open_since = now
                out.append(SaveBreaker(self.paused_until, self.step_n))
        elif o in ("room", "no_room", "login_wall") and f.probe:
            if self.red_warned:
                out.append(Warn("breaker_closed",
                                f"api-live clean again after {now - self.open_since:.0f} s"))
            self.paused_until, self.step_n, self.red_warned = None, -1, False
            out.append(SaveBreaker(None, -1))
        # error / tikrec_fail on a probe: the breaker stays as it is; the
        # next pacer slot probes again.

        a = self.acc.get(f.account)
        if a is None or a is not f.acct:
            return out  # removed, or removed and added back: not this call's
        a.in_flight = False
        if o == "refused":
            # rule 1: the old due time, except for a probe that others are
            # waiting behind (see the header)
            due = f.due
            if f.probe:
                waiting = self._earliest_due()  # this account is not queued
                if waiting is not None and waiting <= now:
                    due = f.emitted + a.interval
            if f.task == "regular":
                self._push_regular(f.account, due)
            else:
                self._push_urgent(f.account, due, f.task)
            return out
        next_due = f.emitted + a.interval
        if o in ("error", "tikrec_fail"):
            if o == "tikrec_fail":
                out += self._trip_tikrec(now, "tikrec failed")
                self._push_urgent(f.account, now, "after_fail")
            self._push_regular(f.account, next_due)
            return out
        a.last_clean = now
        if o == "room":
            if f.kind == "direct" and f.task == "direct":
                # the signer said "no room id" and the direct lookup has one
                self.lost.append(now)
                while self.lost and self.lost[0] < now - self.p.lost_window_s:
                    self.lost.popleft()
                if len(self.lost) >= self.p.lost_trigger:
                    out += self._trip_tikrec(now, f"{len(self.lost)} room ids lost in 1 h")
            a.prev_room = True
            a.strikes = 0
            if ev.live:
                a.recording = True
                out.append(Start(f.account, ev.room_id,
                                 f.kind == "session" or f.account in self.cookies))
                return out
        elif o == "no_room":
            if f.kind == "session":
                self._strike(a, now)
            elif f.kind == "signed":
                if a.prev_room or not self.p.cut:  # rule 6
                    self._push_urgent(f.account, now, "direct")
                else:
                    a.prev_room = False
            else:
                a.prev_room = False
        elif o == "login_wall":
            if f.kind == "session":
                self._strike(a, now)
            elif now >= a.rest_until:
                while self.sessions and self.sessions[0] <= now - self.p.session_window_s:
                    self.sessions.popleft()
                if len(self.sessions) < self.p.session_cap:
                    self.sessions.append(now)
                    self._push_urgent(f.account, now, "session")
        self._push_regular(f.account, next_due)
        return out

    def _strike(self, a: _Acct, now):
        a.strikes += 1
        if a.strikes >= self.p.session_strikes:
            a.strikes, a.rest_until = 0, now + self.p.session_rest_s

    def _trip_tikrec(self, now, why) -> list:
        was_open = now < self.direct_until
        self.direct_until = now + self.p.tikrec_direct_s
        self.lost.clear()
        if was_open:
            return []
        return [Warn("tikrec_direct",
                     f"{why}: every lookup direct for {self.p.tikrec_direct_s:.0f} s")]

    # -- queues --

    def _push_regular(self, name, due):
        a = self.acc[name]
        a.version = next(self.versions)
        a.due = due
        cls = "hot" if self.is_hot(a) else "cold"
        heapq.heappush(self.regular[cls], (due, a.ordinal, name, a.version))

    def _push_urgent(self, name, due, task):
        a = self.acc[name]
        a.urgent = task
        heapq.heappush(self.urgent, (due, a.ordinal, name, task))

    def _valid_regular(self, entry, cls):
        _due, _o, name, version = entry
        a = self.acc.get(name)
        return (a is not None and a.version == version and not a.in_flight
                and not a.recording and (cls == "hot") == self.is_hot(a))

    def _valid_urgent(self, entry):
        _due, _o, name, task = entry
        a = self.acc.get(name)
        return a is not None and a.urgent == task and not a.recording

    def _clean_tops(self):
        while self.urgent and not self._valid_urgent(self.urgent[0]):
            heapq.heappop(self.urgent)
        for cls, h in self.regular.items():
            while h and not self._valid_regular(h[0], cls):
                heapq.heappop(h)

    def _earliest_due(self):
        self._clean_tops()
        dues = [h[0][0] for h in self.regular.values() if h]
        # An urgent task for an account in flight waits for that answer. The
        # urgent heap holds a handful of entries, so a full scan is cheap.
        dues += [e[0] for e in self.urgent
                 if self._valid_urgent(e) and not self.acc[e[2]].in_flight]
        return min(dues) if dues else None

    def _pick(self, now):
        self._clean_tops()
        deferred = []
        try:
            while self.urgent and self.urgent[0][0] <= now:
                entry = heapq.heappop(self.urgent)
                if not self._valid_urgent(entry):
                    continue
                a = self.acc[entry[2]]
                if a.in_flight:
                    deferred.append(entry)
                    continue
                a.urgent = None
                return entry[2], entry[3], entry[0]
        finally:
            for e in deferred:
                heapq.heappush(self.urgent, e)
        for cls in ("hot", "cold"):
            h = self.regular[cls]
            if h and h[0][0] <= now:
                due, _o, name, _v = heapq.heappop(h)
                return name, "regular", due
        return None
