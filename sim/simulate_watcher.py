"""
tiktak §150 Plan A, build step 2: replay real days through the watcher's core.

Drives `core.watcher_core.Core` — the code the real watcher will run — with
replayed time, real tiers, real lives and a model of TikTok's refusals, and
reports what the parameters cost: lateness per class, time to find a live,
refusals, breaker time, the longest gap between clean answers, the drain after
a long pause and the burst after a restart. Runs on the Mac; makes no calls.

The weak point is the refusal model, because our own calls change TikTok's
answers: a replay of the log cannot say what a *different* schedule would have
been refused. So there are two models, and a parameter set must hold in both:

- A, block replay: the real blocks (runs of refused signed lookups, edges at
  the midpoints to the clean answers either side) are fixed windows. Assumes
  our schedule does not move the blocks.
- B, feedback: a block starts at one of our signed calls with odds p(k), k =
  our `api-live` calls in the previous 30 s, fitted on the log; its length is
  drawn from the real blocks. Checked on held-out hours before use: replaying
  the real calls must give the real refusal rate within ±3 points (`--check`).

Direct lookups are almost never refused (12-11 → 12-13: 58 of 18.8k, against
17 % of signed); the models refuse a direct call inside a block only at the
rate the log shows for direct calls inside blocks.

Usage (all data stays off this public repo):
    python -I sim/simulate_watcher.py LOG.csv.gz ACCOUNTS.csv LIVES.csv USERS.txt \
        [--check] [--sweep] [--scenarios] [--from ISO] [--to ISO]
"""

from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import gzip
import heapq
import random
import statistics as st
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.supervisor import read_watchlist_entries  # noqa: E402
from core.watcher_core import (  # noqa: E402
    Answer, Call, Core, Params, RecorderEnded, Recording, SaveBreaker, Start,
    Tick, Warn, Watchlist,
)

LIVENESS = ("tiktok/room-signed", "tiktok/api-live-room")
WINDOW_S = 30.0
K_EDGES = (0, 3, 6, 9, 11, 13, 16, 21)  # buckets of k for p(k)
# A bare name in users.txt (tiktak had no schedule) is polled at the fork's
# -automatic_interval: tiktak's LIVE_RECORDER_INTERVAL, 5 min on prod (round 2).
DEFAULT_INTERVAL_MIN = 5


def ts(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%m-%d %H:%M")


def kbucket(k: int) -> int:
    return bisect.bisect_right(K_EDGES, k) - 1


# --- the data ----------------------------------------------------------------


@dataclass
class Data:
    calls: list  # (t, endpoint, status, username, latency_s)
    intervals: dict  # username -> s
    lives: dict  # username -> [(start, end)]
    p_noroom: dict  # username -> odds a clean signed answer has no room id
    cookies: frozenset = frozenset()  # accounts polled with the session (§100)


def load(log, accounts, lives, users) -> Data:
    names = {}
    with open(accounts) as f:
        for r in csv.DictReader(f):
            names[r["id"]] = r["username"]
    calls = []
    with gzip.open(log, "rt") as f:
        for r in csv.DictReader(f):
            if r["subsystem"] == "recorder-liveness" and r["endpoint"] in LIVENESS:
                lat = float(r["latency_ms"]) / 1000 if r["latency_ms"] else 1.0
                calls.append((ts(r["ts"]), r["endpoint"], r["status"],
                              names.get(r["account_id"], r["account_id"]), lat))
    calls.sort()
    # The fork's own parser: a hand-rolled one dropped every `name 5 cookies`
    # line (the §100 login-walled accounts, 7 of 203 on 12-13).
    intervals, cookies = {}, set()
    for e in read_watchlist_entries(users):
        intervals[e.username] = (e.interval_min or DEFAULT_INTERVAL_MIN) * 60.0
        if e.session:
            cookies.add(e.username)
    raw = {}
    with open(lives) as f:
        for r in csv.DictReader(f):
            s = ts(r["started_at"])
            e = s + float(r["duration"] or 0)
            e = min(e, ts(r["archived_at"]))  # §141: a holed file runs long
            raw.setdefault(r["username"], []).append((s, e))
    merged = {}
    for u, ws in raw.items():
        out = []
        for s, e in sorted(ws):
            if out and s - out[-1][1] < 600:  # a stream restart, one live
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        merged[u] = out
    # Under level 0 every clean signed "no room id" is followed by a direct
    # lookup, so direct / clean signed = the odds of "no room id".
    n_signed, n_direct = {}, {}
    for t, ep, status, u, _ in calls:
        if status == "200":
            d = n_signed if ep == LIVENESS[0] else n_direct
            d[u] = d.get(u, 0) + 1
    p = {u: min(1.0, n_direct.get(u, 0) / n) for u, n in n_signed.items() if n >= 20}
    return Data(calls, intervals, merged, p, frozenset(cookies))


def live_at(lives, u, t):
    for s, e in lives.get(u, ()):
        if s <= t < e:
            return (s, e)
    return None


# --- refusal models ------------------------------------------------------------


def real_blocks(calls, a, b):
    """Runs of refused signed lookups in [a, b), edges at the midpoints."""
    signed = [(t, st_) for t, ep, st_, _u, _l in calls
              if ep == LIVENESS[0] and st_ in ("200", "403") and a <= t < b]
    blocks, run, prev_clean = [], None, a
    for t, status in signed:
        if status == "403":
            run = run or [t, t]
            run[1] = t
        else:
            if run:
                blocks.append(((prev_clean + run[0]) / 2, (run[1] + t) / 2))
                run = None
            prev_clean = t
    return blocks


class BlockSet:
    def __init__(self, blocks):
        self.starts = [s for s, _ in blocks]
        self.blocks = list(blocks)

    def add(self, s, e):
        i = bisect.bisect(self.starts, s)
        self.starts.insert(i, s)
        self.blocks.insert(i, (s, e))

    def inside(self, t):
        i = bisect.bisect(self.starts, t) - 1
        # a few blocks may overlap after `add`; look back a little
        for j in range(i, max(-1, i - 4), -1):
            if self.blocks[j][0] <= t < self.blocks[j][1]:
                return True
        return False


@dataclass
class Fit:
    p_start: list  # per k bucket
    lengths: list
    p_direct_in_block: float


def fit(calls, blocks: BlockSet, a, b) -> Fit:
    api = [t for t, ep, s, _u, _l in calls if a - WINDOW_S <= t < b]
    starts = [s for s, _ in blocks.blocks]
    n = [0] * len(K_EDGES)
    hit = [0] * len(K_EDGES)
    first_of_block = set()
    for s, _e in blocks.blocks:  # the first signed call at or after each start
        first_of_block.add(s)
    signed = [(t, s) for t, ep, s, _u, _l in calls
              if ep == LIVENESS[0] and s in ("200", "403") and a <= t < b]
    bi = 0
    seen_block = set()
    d_in = d_ref = 0
    for t, status in signed:
        k = bisect.bisect_left(api, t) - bisect.bisect_left(api, t - WINDOW_S)
        j = bisect.bisect(starts, t) - 1
        in_block = j >= 0 and blocks.blocks[j][0] <= t < blocks.blocks[j][1]
        if in_block and j in seen_block:
            continue  # inside a block already started: not a trial
        kb = kbucket(k)
        n[kb] += 1
        if in_block:
            seen_block.add(j)
            hit[kb] += 1
    for t, ep, s, _u, _l in calls:
        if ep == LIVENESS[1] and a <= t < b and s in ("200", "403") and blocks.inside(t):
            d_in += 1
            d_ref += s == "403"
    lengths = [e - s for s, e in blocks.blocks if a <= s < b]
    p = [h / m if m else 0.0 for h, m in zip(hit, n)]
    return Fit(p, lengths, d_ref / d_in if d_in else 0.0)


class ModelA:
    name = "A"

    def __init__(self, blocks: BlockSet, f: Fit, rng):
        self.b, self.f, self.rng = blocks, f, rng

    def refused(self, t, kind, recent):
        if not self.b.inside(t):
            return False
        return kind != "direct" or self.rng.random() < self.f.p_direct_in_block

    def force(self, s, e):
        self.b.add(s, e)


class ModelB:
    name = "B"

    def __init__(self, f: Fit, rng):
        self.f, self.rng = f, rng
        self.b = BlockSet([])

    def refused(self, t, kind, recent):
        if self.b.inside(t):
            return kind != "direct" or self.rng.random() < self.f.p_direct_in_block
        if kind == "direct":
            return False
        k = len(recent)
        if self.rng.random() < self.f.p_start[kbucket(k)]:
            self.b.add(t, t + self.rng.choice(self.f.lengths))
            return True
        return False

    def force(self, s, e):
        self.b.add(s, e)


def check(data: Data, a, b, mid):
    """The falsifier for model B, written before any run: fitted on [a, mid),
    the real calls of [mid, b) replayed through it must give the real
    signed refusal rate within ±3 points."""
    bl = BlockSet(real_blocks(data.calls, a, mid))
    f = fit(data.calls, bl, a, mid)
    print("p(block starts at a signed call | k api-live calls in the 30 s before):")
    print("  " + "  ".join(f"k>={K_EDGES[i]}: {100 * p:.1f}%" for i, p in enumerate(f.p_start)))
    print(f"  block length median {st.median(f.lengths):.0f} s; "
          f"direct calls refused inside a block {100 * f.p_direct_in_block:.1f}%")
    def replay(x, y, label):
        held = [c for c in data.calls if x <= c[0] < y and c[2] in ("200", "403")]
        real = sum(c[2] == "403" for c in held if c[1] == LIVENESS[0])
        n_signed = sum(c[1] == LIVENESS[0] for c in held)
        rates = []
        for seed in range(5):
            m = ModelB(f, random.Random(seed))
            recent, ref = [], 0
            for t, ep, s, _u, _l in held:
                while recent and recent[0] < t - WINDOW_S:
                    recent.pop(0)
                kind = "signed" if ep == LIVENESS[0] else "direct"
                if m.refused(t, kind, recent) and kind == "signed":
                    ref += 1
                recent.append(t)
            rates.append(100 * ref / n_signed)
        real_p = 100 * real / n_signed
        ok = all(abs(r - real_p) <= 3 for r in rates)
        print(f"{label} {iso(x)} → {iso(y)}: real signed refused {real_p:.1f}%, "
              f"model B {', '.join(f'{r:.1f}' for r in rates)}% → {'PASS' if ok else 'FAIL'}")
        return ok

    replay(a, mid, "in-sample")
    for d0 in range(int(a // 86400), int(b // 86400) + 1):  # the real rate per UTC day
        x, y = max(a, d0 * 86400.0), min(b, (d0 + 1) * 86400.0)
        rows = [c for c in data.calls if x <= c[0] < y and c[1] == LIVENESS[0]
                and c[2] in ("200", "403")]
        if rows:
            print(f"  real {iso(x)} → {iso(y)}: {100 * sum(c[2] == '403' for c in rows) / len(rows):.1f}%"
                  f" of {len(rows)} signed")
    return replay(mid, b, "held-out")


# --- one run -------------------------------------------------------------------


@dataclass
class Scenario:
    name: str = "base"
    tikrec_down: tuple | None = None  # (start, end): signed lookups fail
    force_block: tuple | None = None  # (start, end): every signed call refused
    restart_at: float | None = None
    extra_cold: int = 0
    live_miss: float = 0.0  # odds the signer says "no room id" during a live (§30)


@dataclass
class Result:
    calls: list = field(default_factory=list)  # (t, Call, outcome)
    starts: list = field(default_factory=list)  # (t, account, lag)
    missed: int = 0
    warns: list = field(default_factory=list)
    open_s: float = 0.0
    pauses: int = 0
    max_step: int = -1
    gaps: dict = field(default_factory=dict)  # account -> longest clean gap


def simulate(data: Data, params: Params, model, a, b, sc: Scenario, seed=0) -> Result:
    rng = random.Random(seed)
    intervals = {u: s for u, s in data.intervals.items()}
    p_noroom = dict(data.p_noroom)
    if sc.extra_cold:
        # New accounts join the cold tier (20 min); each borrows the "no room
        # id" odds of a random existing account. Sampled with replacement, so a
        # watch-list with few or no cold rows still works (review round 3).
        pool = sorted(intervals)
        for i in range(sc.extra_cold):
            u = rng.choice(pool)
            intervals[f"extra{i}"] = 1200.0
            p_noroom[f"extra{i}"] = p_noroom.get(u, 1.0)
    lats = [c[4] for c in data.calls if c[2] == "200" and c[4] > 0] or [1.0]
    if sc.force_block:
        model.force(*sc.force_block)
    res = Result()
    events = []  # (t, seq, kind, payload, gen)
    seq = iter(range(10 ** 9))
    gen = 0
    recording = set()
    last_clean = {}
    recent = []  # api-live call times in the last 30 s

    def new_core(t, saved):
        core = Core(params, now=t, saved_breaker=saved)
        core.step(t, Watchlist(intervals, data.cookies))
        core.step(t, Recording(frozenset(recording)))
        return core

    # accounts live at the start are recording, as on a real restart
    for u in intervals:
        w = live_at(data.lives, u, a)
        if w:
            recording.add(u)
            heapq.heappush(events, (w[1] + 30, next(seq), "end", u, -1))
    for u, ws in data.lives.items():
        for s, e in ws:
            if a + 600 <= s < b and u in intervals:
                heapq.heappush(events, (s, next(seq), "live", (u, s, e), -1))
    if sc.restart_at:
        heapq.heappush(events, (sc.restart_at, next(seq), "restart", None, -1))
    core = new_core(a, None)
    saved = None
    open_at = None
    found = {}
    rooms = {}  # room id -> the live window it was seen in
    now = a
    while True:
        wake = core.next_wake(now)
        te = events[0][0] if events else None
        if wake is not None and (te is None or wake <= te):
            if wake >= b:
                break
            now = wake
            acts = core.step(now, Tick())
        elif te is not None and te < b:
            now, _s, kind, payload, g = heapq.heappop(events)
            acts = []
            if kind == "answer":
                if g != gen:
                    continue  # the process that asked is gone
                call, outcome, live, room = payload
                acts = core.step(now, Answer(call.call_id, outcome, live, room))
                if outcome in ("room", "no_room", "login_wall"):
                    u = call.account
                    if u in last_clean and u not in recording:
                        gap = now - last_clean[u]
                        res.gaps[u] = max(res.gaps.get(u, 0.0), gap)
                    last_clean[u] = now
            elif kind == "end":
                recording.discard(payload)
                last_clean[payload] = now  # a gap starts again after the live
                acts = core.step(now, RecorderEnded(payload))
            elif kind == "live":
                u, s, e = payload
                heapq.heappush(events, (e, next(seq), "missed?", (u, s), -1))
            elif kind == "missed?":
                if payload not in found:
                    res.missed += 1
            elif kind == "restart":
                gen += 1
                core = new_core(now, saved)  # a new process; Core sleeps one pacer interval
        else:
            break
        for act in acts:
            if isinstance(act, Call):
                u = act.account
                outcome, live, room = "no_room", False, None
                hits_api = True
                if (sc.tikrec_down and act.kind == "signed"
                        and sc.tikrec_down[0] <= now < sc.tikrec_down[1]):
                    outcome, hits_api = "tikrec_fail", False
                else:
                    while recent and recent[0] < now - WINDOW_S:
                        recent.pop(0)
                    if model.refused(now, act.kind, recent):
                        outcome = "refused"
                    else:
                        w = live_at(data.lives, u, now)
                        if w and act.kind == "signed" and rng.random() < sc.live_miss:
                            pass  # the signer misses a live room (§30): "no room id"
                        elif w:
                            room = f"r-{u}-{w[0]:.0f}"
                            rooms[room] = w  # Start comes one latency later
                            outcome, live = "room", True
                        elif act.kind == "signed" and rng.random() >= p_noroom.get(u, 1.0):
                            outcome = "room"
                    recent.append(now)
                res.calls.append((now, act, outcome))
                heapq.heappush(events, (now + rng.choice(lats), next(seq), "answer",
                                        (act, outcome, live, room), gen))
            elif isinstance(act, Start):
                u = act.account
                # The window seen at call time: the live may have ended during
                # the answer's latency, and a Start with no "end" event left
                # the account recording (unpolled) for the rest of the run.
                w = rooms[act.room_id]
                recording.add(u)
                found[(u, w[0])] = True
                if w[0] >= a + 600:
                    res.starts.append((now, u, now - w[0]))
                heapq.heappush(events, (max(now, w[1]) + 30, next(seq), "end", u, -1))
            elif isinstance(act, SaveBreaker):
                saved = ((act.paused_until, act.step, act.open_since, act.red_sent)
                         if act.paused_until else None)
                if act.paused_until and open_at is None:
                    open_at = now
                    res.pauses += 1
                if act.paused_until:
                    res.max_step = max(res.max_step, act.step)
                if act.paused_until is None and open_at is not None:
                    res.open_s += now - open_at
                    open_at = None
            elif isinstance(act, Warn):
                res.warns.append((now, act.code))
    if open_at is not None:
        res.open_s += b - open_at
    return res


# --- reports -------------------------------------------------------------------


def pct(v, q):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def summarize(res: Result, params: Params, a, b, intervals):
    days = (b - a) / 86400
    api = [(t, c, o) for t, c, o in res.calls if o != "tikrec_fail"]
    ref = sum(o == "refused" for _t, _c, o in api)
    late = {"hot": [], "cold": [], "urgent": []}
    for t, c, o in res.calls:
        if c.urgent:
            late["urgent"].append(t - c.due)
        else:
            iv = intervals.get(c.account, 1200)
            late["hot" if iv <= params.hot_max_s else "cold"].append(t - c.due)
    lags = [lag for _t, _u, lag in res.starts]
    gaps = sorted(res.gaps.values())
    worst = gaps[int(0.9 * len(gaps)):] if gaps else [0]
    return {
        "api/day": len(api) / days,
        "direct/day": sum(c.kind == "direct" for _t, c, _o in api) / days,
        "refused%": 100 * ref / max(1, len(api)),
        "refused/day": ref / days,
        "hot late p95": pct(late["hot"], .95), "hot late max": max(late["hot"] or [0]),
        "cold late p95": pct(late["cold"], .95), "cold late max": max(late["cold"] or [0]),
        "find live p50": pct(lags, .5), "find live max": max(lags or [0]),
        "missed": res.missed,
        "open h/day": res.open_s / 3600 / days, "pauses/day": res.pauses / days,
        "max step": res.max_step,
        "gap worst decile (min)": st.mean(worst) / 60,
        "red": sum(w == "breaker_red" for _t, w in res.warns),
    }


def real_today(data: Data, a, b):
    """The same numbers from the log, for the row "today" (202 monitors)."""
    days = (b - a) / 86400
    rows = [c for c in data.calls if a <= c[0] < b]
    signed = [c for c in rows if c[1] == LIVENESS[0]]
    ref = sum(c[2] == "403" for c in rows)
    last, gaps = {}, {}
    for t, ep, s, u, _l in rows:
        if s == "200":
            if u in last and not any(last[u] < x[1] and x[0] < t
                                     for x in data.lives.get(u, ())):
                gaps[u] = max(gaps.get(u, 0.0), t - last[u])
            last[u] = t
    g = sorted(gaps.values())
    return {
        "api/day": len(rows) / days,
        "direct/day": (len(rows) - len(signed)) / days,
        "refused%": 100 * ref / len(rows), "refused/day": ref / days,
        "gap worst decile (min)": st.mean(g[int(0.9 * len(g)):]) / 60,
    }


COLS = ("api/day", "direct/day", "refused%", "refused/day", "hot late p95",
        "hot late max", "cold late p95", "cold late max", "find live p50",
        "find live max", "missed", "open h/day", "pauses/day", "max step",
        "gap worst decile (min)", "red")


def row(label, d):
    cells = []
    for k in COLS:
        v = d.get(k)
        cells.append("" if v is None else f"{v:.0f}" if isinstance(v, int) or abs(v) >= 100
                     else f"{v:.1f}")
    return f"| {label} | " + " | ".join(cells) + " |"


def header():
    return ("| run | " + " | ".join(COLS) + " |\n|" + "---|" * (len(COLS) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"), ap.add_argument("accounts")
    ap.add_argument("lives"), ap.add_argument("users")
    ap.add_argument("--from", dest="a", default="2026-12-11T01:00Z")
    ap.add_argument("--to", dest="b", default="2026-12-13T02:00Z")
    ap.add_argument("--fit-to", default="2026-12-12T00:00Z")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--scenarios", action="store_true")
    ap.add_argument("--models", default="A", help="A, B or AB")
    args = ap.parse_args()
    data = load(args.log, args.accounts, args.lives, args.users)
    a, b = ts(args.a), ts(args.b)
    print(f"{len(data.calls)} liveness calls, {len(data.intervals)} accounts, "
          f"{sum(len(v) for v in data.lives.values())} lives; {iso(a)} → {iso(b)} UTC")
    if args.check:
        check(data, a, b, ts(args.fit_to))
    blocks = BlockSet(real_blocks(data.calls, a, b))
    f = fit(data.calls, blocks, a, b)

    def models(seed):
        # B only on request: it failed its held-out check on 12-12 (TikTok's
        # own level drifted 15 → 19 → 26 % at a steady call volume, which a
        # k-only model cannot see). Its k-curve is also a correlation: the
        # quiet seconds it learns from may be TikTok's quiet seconds.
        out = []
        if "A" in args.models:
            out.append(ModelA(BlockSet(blocks.blocks), f, random.Random(seed)))
        if "B" in args.models:
            out.append(ModelB(f, random.Random(seed)))
        return out

    base = Params()
    if args.sweep:
        print(header())
        print(row("today (log)", real_today(data, a, b)))
        for m in models(0):
            off = replace(base, pacer=False, breaker=False, cut=False)
            r = simulate(data, off, m, a, b, Scenario())
            print(row(f"{m.name} all off", summarize(r, off, a, b, data.intervals)))
        for pacer in (2.0, 2.5, 3.0):
            for pause in (15.0, 30.0, 60.0):
                for ceiling in (300.0, 600.0, 1200.0):
                    p = replace(base, pacer_s=pacer, pause_s=pause, ceiling_s=ceiling)
                    for m in models(0):
                        r = simulate(data, p, m, a, b, Scenario())
                        print(row(f"{m.name} {pacer}/{pause:.0f}/{ceiling:.0f}",
                                  summarize(r, p, a, b, data.intervals)), flush=True)
    if args.scenarios:
        print(header())
        mid = a + 86400 * 0.5 + 3 * 3600
        scs = [
            Scenario("base"),
            Scenario("tikrec down 12-11 09:23–09:35",
                     tikrec_down=(ts("2026-12-11T09:23Z"), ts("2026-12-11T09:35Z"))),
            Scenario("10-min block", force_block=(mid, mid + 600)),
            Scenario("restart mid-day", restart_at=mid),
            Scenario("+50 cold accounts", extra_cold=50),
        ]
        for sc in scs:
            for m in models(0):
                r = simulate(data, base, m, a, b, sc)
                d = summarize(r, base, a, b, data.intervals)
                print(row(f"{m.name} {sc.name}", d))
                if sc.force_block:
                    after = [t - c.due for t, c, _o in r.calls
                             if mid + 600 <= t < mid + 2400 and not c.urgent
                             and data.intervals.get(c.account, 1200) > base.hot_max_s]
                    print(f"  drain: cold lateness in the 30 min after the block: "
                          f"max {max(after or [0]) / 60:.1f} min")
                if sc.restart_at:
                    first = [(t, o) for t, _c, o in r.calls if mid <= t < mid + 300]
                    print(f"  restart: {len(first)} calls in the first 5 min, "
                          f"{sum(o == 'refused' for _t, o in first)} refused")
                if sc.tikrec_down:
                    print(f"  warns: {[(iso(t), w) for t, w in r.warns if w.startswith('tikrec')]}")
        # The cut's cost: the signer missing a live room (§30). The log
        # cannot give these odds (a monitor stops asking once it records), so
        # this is a sensitivity row, not a prediction; experiment 1 measures it.
        for miss in (0.1, 0.3):
            for cut in (True, False):
                p = replace(base, cut=cut)
                for m in models(0):
                    r = simulate(data, p, m, a, b, Scenario(live_miss=miss))
                    print(row(f"{m.name} signer misses {miss:.0%} in lives, cut {'on' if cut else 'off'}",
                              summarize(r, p, a, b, data.intervals)))


if __name__ == "__main__":
    main()
