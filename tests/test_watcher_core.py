"""
tiktak §150 Plan A, build step 2: the watcher's core, rule by rule.

The core is pure: `step(now, event) -> actions`, no clock, no threads, no I/O,
so every rule is pinned here with a fake clock. The simulator and (step 3) the
real watcher both drive this same module, so a rule that is wrong here is
wrong in the parameters the simulator picks and in prod.

🚨 Failure modes pinned here, each one a mistake made or argued in the plan's
seven review rounds (tiktak `docs/recorder-liveness.md` §150):
- a refused account rescheduled a full interval out (it must go first after
  the pause: rule 1), except a refused probe with others due, which must be (one
  account that TikTok always refuses was every probe, and the fleet went
  blind); or lateness counted from the last *clean* answer (an
  always-failing account then hogs the queue);
- cold accounts served before overdue hot ones (rule 2: fixed priority);
- every refusal of the up-to-4 calls in flight doubling the pause (only the
  probe's refusal may: rule 4);
- a breaker that never closes (no latch), or a saved `paused_until` far in the
  future freezing a restarted watcher (rule 8: capped at the ceiling);
- a restart that polls an account already recording (rule 8 asks first).
"""

import pytest

from core.watcher_core import (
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

HOT, COLD = 300.0, 1200.0


def make(accounts=None, now=0.0, params=None, saved=None, recording=()):
    """A started core: watch-list read, supervisor answered, start sleep done."""
    core = Core(params or Params(), now=now, saved_breaker=saved)
    core.step(now, Watchlist(accounts or {"h1": HOT, "c1": COLD}))
    core.step(now, Recording(frozenset(recording)))
    return core


def calls(actions):
    return [a for a in actions if isinstance(a, Call)]


def run_until(core, now, until, answer=None):
    """Tick at each wake time; answer every call at once with `answer(call)`
    (default: a clean "no room"). Returns [(time, Call)]."""
    out = []
    answer = answer or (lambda c: Answer(c.call_id, "no_room"))
    while True:
        wake = core.next_wake(now)
        if wake is None or wake > until:
            return out
        now = max(now, wake)
        for c in calls(core.step(now, Tick())):
            out.append((now, c))
            core.step(now, answer(c))


# --- rule 8: start ---------------------------------------------------------


def test_no_call_before_the_supervisor_says_who_is_recording():
    core = Core(Params(), now=0.0)
    core.step(0.0, Watchlist({"h1": HOT}))
    assert core.next_wake(100.0) is None
    assert calls(core.step(100.0, Tick())) == []


def test_start_sleeps_one_pacer_interval_then_hot_first():
    core = make({"c1": COLD, "c2": COLD, "h1": HOT, "h2": HOT})
    assert calls(core.step(0.0, Tick())) == []
    got = run_until(core, 0.0, 30.0)
    names = [c.account for _, c in got]
    assert names[:2] == ["h1", "h2"] and set(names[2:4]) == {"c1", "c2"}
    assert got[0][0] == pytest.approx(2.5)


def test_an_account_already_recording_is_not_polled_after_a_restart():
    core = make({"h1": HOT, "h2": HOT}, recording={"h1"})
    names = {c.account for _, c in run_until(core, 0.0, 60.0)}
    assert names == {"h2"}


def test_a_saved_breaker_is_obeyed_but_capped_at_the_ceiling():
    p = Params()
    core = make(now=1000.0, saved=(1000.0 + 5 * 86400, 3))
    got = run_until(core, 1000.0, 1000.0 + p.ceiling_s + 60)
    assert got, "a far-future saved pause froze the watcher"
    assert got[0][0] == pytest.approx(1000.0 + p.ceiling_s)
    assert got[0][1].probe


# --- rules 1 and 3: due times and the pacer --------------------------------


def test_the_pacer_spaces_every_call():
    accounts = {f"h{i}": HOT for i in range(20)}
    got = run_until(make(accounts), 0.0, 120.0)
    times = [t for t, _ in got]
    assert len(times) == 20
    assert min(b - a for a, b in zip(times, times[1:])) >= 2.5 - 1e-9


def test_each_account_comes_back_one_interval_after_its_attempt():
    got = run_until(make({"h1": HOT}), 0.0, 1000.0)
    times = [t for t, _ in got]
    assert times == pytest.approx([2.5, 302.5, 602.5, 902.5])


def test_too_much_work_makes_accounts_late_never_skipped():
    accounts = {f"h{i}": 60.0 for i in range(60)}  # 1 call/s of demand
    got = run_until(make(accounts), 0.0, 3600.0)
    per = {}
    for _, c in got:
        per[c.account] = per.get(c.account, 0) + 1
    assert set(per) == set(accounts)
    assert max(per.values()) - min(per.values()) <= 1


def test_a_refused_account_keeps_its_due_time_and_goes_first_after_the_pause():
    core = make({"h1": HOT, "h2": HOT})
    (c1,) = calls(core.step(2.5, Tick()))
    assert c1.account == "h1"
    core.step(3.0, Answer(c1.call_id, "refused"))
    probe = run_until(core, 3.0, 40.0)
    assert probe[0][1].account == "h1" and probe[0][1].probe
    assert probe[0][0] == pytest.approx(13.0)


@pytest.mark.parametrize("refused", ["h1", "c1"])
def test_one_always_refused_account_does_not_stop_the_others(refused):
    # Prod 12-22: a refused probe kept its due time, so it was the next probe
    # too. One account TikTok refused every time held the breaker open for
    # 30 h and nobody else was polled. "c1" is alone in its class; "h1" is in
    # the class that goes first.
    accounts = {"h1": HOT, "c1": COLD, "c2": COLD}

    def answer(c):
        return Answer(c.call_id, "refused" if c.account == refused else "no_room")

    core = make(accounts)
    got = run_until(core, 0.0, 7200.0, answer)
    n = {a: sum(c.account == a for _, c in got) for a in accounts}
    for name in set(accounts) - {refused}:
        assert n[name] >= 7200.0 / accounts[name] - 1, n
    assert core.blind(7200.0) == [refused]


def test_a_refused_urgent_probe_goes_to_the_back_too():
    # The urgent class goes before every other: a recheck refused each time
    # would be every probe.
    core = make({"h1": HOT, "h2": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "room", live=True, room_id="r"))
    core.step(10.0, RecorderEnded(c.account))

    def answer(call):
        return Answer(call.call_id, "refused" if call.account == "h1" else "no_room")

    got = run_until(core, 10.0, 3000.0, answer)
    assert sum(call.account == "h2" for _, call in got) >= 9


def test_another_failure_waits_the_normal_interval():
    core = make({"h1": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(3.0, Answer(c.call_id, "error"))
    got = run_until(core, 3.0, 400.0)
    assert [t for t, _ in got] == pytest.approx([302.5])


def test_an_always_failing_account_does_not_hog_the_queue():
    accounts = {"dead": HOT, "h1": HOT}

    def answer(c):
        return Answer(c.call_id, "error" if c.account == "dead" else "no_room")

    got = run_until(make(accounts), 0.0, 3000.0, answer)
    n = {a: sum(c.account == a for _, c in got) for a in accounts}
    assert n["dead"] == n["h1"]


# --- rule 2: order ---------------------------------------------------------


def test_an_overdue_hot_account_goes_before_a_more_overdue_cold_one():
    # c1 is listed first and both are due at start; hot still goes first.
    core = make({"c1": COLD, "h1": HOT}, params=Params(pacer_s=100.0))
    order = [c.account for _, c in run_until(core, 0.0, 2000.0)]
    assert order[:2] == ["h1", "c1"]


def test_cold_waits_while_hot_is_overdue_even_when_cold_is_later():
    # 4 hot accounts at a 300 s interval and a 100 s pacer: hot alone needs
    # 400 s per round, so hot is always overdue and cold never gets a slot.
    core = make({"c1": COLD, **{f"h{i}": HOT for i in range(4)}},
                params=Params(pacer_s=100.0))
    order = [c.account for _, c in run_until(core, 0.0, 3000.0)]
    assert "c1" not in order


def test_inside_a_class_the_most_overdue_goes_first():
    core = make({"h1": HOT, "h2": HOT}, params=Params(pacer_s=200.0))
    got = run_until(core, 0.0, 1500.0)
    order = [c.account for _, c in got]
    assert order[:4] == ["h1", "h2", "h1", "h2"]


# --- rule 4: the breaker ---------------------------------------------------


def test_one_refusal_pauses_then_one_probe_and_a_clean_probe_closes():
    core = make({f"h{i}": HOT for i in range(10)})
    (c,) = calls(core.step(2.5, Tick()))
    acts = core.step(3.0, Answer(c.call_id, "refused"))
    assert any(isinstance(a, SaveBreaker) and a.step == 0 for a in acts)
    assert calls(core.step(10.0, Tick())) == []
    (probe,) = calls(core.step(13.0, Tick()))
    assert probe.probe
    assert calls(core.step(20.0, Tick())) == [], "a second call while the probe is out"
    acts = core.step(21.0, Answer(probe.call_id, "no_room"))
    assert any(isinstance(a, SaveBreaker) and a.paused_until is None for a in acts)
    assert calls(core.step(21.0, Tick()))


def test_the_step_is_capped_so_a_long_block_cannot_overflow():
    """Review 12-14: `pause_s * 2 ** step` overflows a float at step 1024
    (~17 h of refused probes at the 60 s ceiling), and the saved step brought
    the crash back at every restart."""
    p = Params()
    core = make({"h1": HOT}, now=0.0, params=p, saved=(10.0, 10**6))
    assert core.step_n <= 30
    now = core.next_wake(0.0)
    (probe,) = calls(core.step(now, Tick()))
    core.step(now, Answer(probe.call_id, "refused"))  # raised OverflowError before
    assert core.paused_until - now == pytest.approx(p.ceiling_s)
    assert core.step_n <= 30


def test_a_refused_probe_doubles_up_to_the_ceiling():
    p = Params()
    core = make({f"h{i}": HOT for i in range(5)}, params=p)
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "refused"))
    now, pauses = 2.5, []
    for _ in range(8):
        wake = core.next_wake(now)
        pauses.append(wake - now)
        now = wake
        (probe,) = calls(core.step(now, Tick()))
        assert probe.probe
        core.step(now, Answer(probe.call_id, "refused"))
    assert pauses == pytest.approx([10, 20, 40, 60, 60, 60, 60, 60])


def test_refusals_of_calls_already_in_flight_do_not_double_the_pause():
    core = make({f"h{i}": HOT for i in range(5)}, params=Params(pacer_s=0.1))
    out = []
    for t in (2.5, 2.6, 2.7):
        out += calls(core.step(t, Tick()))
    assert len(out) == 3
    # Staggered answers: a later refusal must neither restart the pause
    # (14.0) nor double it (24.0); the pause runs from the first one.
    for c, t in zip(out, (3.0, 3.5, 4.0)):
        core.step(t, Answer(c.call_id, "refused"))
    assert core.next_wake(4.0) == pytest.approx(13.0)


def test_red_after_an_hour_open_then_closes_by_itself():
    core = make({f"h{i}": HOT for i in range(5)})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "refused"))
    now, warned = 2.5, []
    while now < 2.5 + 3700:
        now = core.next_wake(now)
        acts = core.step(now, Tick())
        warned += [a for a in acts if isinstance(a, Warn)]
        for p in calls(acts):
            core.step(now, Answer(p.call_id, "refused"))
    assert [w.code for w in warned] == ["breaker_red"]
    (probe,) = calls(core.step(core.next_wake(now), Tick()))
    acts = core.step(now + 700, Answer(probe.call_id, "no_room"))
    assert any(isinstance(a, Warn) and a.code == "breaker_closed" for a in acts)


def test_the_breaker_switched_off_never_pauses():
    core = make({f"h{i}": HOT for i in range(5)}, params=Params(breaker=False))
    (c,) = calls(core.step(2.5, Tick()))
    assert not [a for a in core.step(3.0, Answer(c.call_id, "refused"))
                if isinstance(a, SaveBreaker)]
    assert core.next_wake(3.0) == pytest.approx(5.0)


# --- rule 5: the tikrec breaker --------------------------------------------


def test_a_tikrec_failure_sends_every_lookup_direct_for_ten_minutes():
    core = make({f"h{i}": HOT for i in range(5)})
    (c,) = calls(core.step(2.5, Tick()))
    acts = core.step(3.0, Answer(c.call_id, "tikrec_fail"))
    assert any(isinstance(a, Warn) and a.code == "tikrec_direct" for a in acts)
    got = run_until(core, 3.0, 600.0)
    assert {c.kind for _, c in got} == {"direct"}
    assert got[0][1].account == "h0", "the failed account's lookup was dropped"
    later = run_until(core, 603.0, 1000.0)
    assert {c.kind for _, c in later} == {"signed"}


def test_three_room_ids_lost_by_the_signer_in_an_hour_trip_it_too():
    core = make({f"h{i}": HOT for i in range(5)})
    seen = set()

    def answer(c):
        # Every account had a room id once; the signer then drops it, and the
        # direct lookup still finds one: a signer answering without ids (§30).
        if c.kind == "direct":
            return Answer(c.call_id, "room", live=False)
        if c.account not in seen:
            seen.add(c.account)
            return Answer(c.call_id, "room", live=False)
        return Answer(c.call_id, "no_room")

    warned = []
    now = 0.0
    while now < 900:
        now = core.next_wake(now)
        for c in calls(acts := core.step(now, Tick())):
            warned += [a for a in core.step(now, answer(c)) if isinstance(a, Warn)]
    assert "tikrec_direct" in [w.code for w in warned]


# --- rule 6: the cut -------------------------------------------------------


def test_the_cut_goes_direct_only_after_an_answer_with_a_room_id():
    core = make({"h1": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "no_room"))
    assert [x.kind for _, x in run_until(core, 2.5, 300.0)] == []
    (c,) = calls(core.step(302.5, Tick()))
    core.step(302.5, Answer(c.call_id, "room", live=False))
    (c,) = calls(core.step(602.5, Tick()))
    core.step(602.5, Answer(c.call_id, "no_room"))
    got = run_until(core, 602.5, 700.0)
    assert [x.kind for _, x in got] == ["direct"]
    assert got[0][0] == pytest.approx(605.0), "urgent must not wait a full interval"


def test_without_the_cut_every_signed_no_room_goes_direct():
    core = make({"h1": HOT}, params=Params(cut=False))
    got = run_until(core, 0.0, 10.0)
    assert [c.kind for _, c in got] == ["signed", "direct"]


def test_a_refused_direct_leaves_previous_as_it_was():
    core = make({"h1": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "room", live=False))
    (c,) = calls(core.step(302.5, Tick()))
    core.step(302.5, Answer(c.call_id, "no_room"))
    (d,) = calls(core.step(305.0, Tick()))
    assert d.kind == "direct"
    core.step(305.0, Answer(d.call_id, "refused"))
    (again,) = calls(core.step(core.next_wake(305.0), Tick()))
    assert again.kind == "direct" and again.probe


# --- rule 7: urgent class, and lives ---------------------------------------


def test_a_live_answer_starts_a_recorder_and_stops_polling_until_it_ends():
    core = make({"h1": HOT, "h2": HOT})
    got = []

    def answer(c):
        return Answer(c.call_id, "room", live=(c.account == "h1"), room_id="r1")

    now = 0.0
    starts = []
    while now < 1000:
        now = core.next_wake(now)
        for c in calls(core.step(now, Tick())):
            got.append(c.account)
            starts += [a for a in core.step(now, answer(c)) if isinstance(a, Start)]
    assert [s.account for s in starts] == ["h1"] and starts[0].room_id == "r1"
    assert got.count("h1") == 1


def test_the_recheck_comes_two_minutes_after_a_recorder_ends():
    core = make({"h1": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "room", live=True, room_id="r"))
    core.step(5000.0, RecorderEnded("h1"))
    got = run_until(core, 5000.0, 5400.0)
    # The recheck, then rule 6's one direct lookup (the account had a room
    # id), then nothing until one interval after that direct call.
    assert [(t, c.kind, c.urgent) for t, c in got] == [
        (pytest.approx(5120.0), "signed", True),
        (pytest.approx(5122.5), "direct", True),
    ]


def test_the_login_wall_retry_uses_the_session_capped_and_rested():
    accounts = {f"h{i}": HOT for i in range(10)}
    core = make(accounts, params=Params(pacer_s=1.0))

    def answer(c):
        if c.kind == "session":
            return Answer(c.call_id, "login_wall")  # fruitless
        return Answer(c.call_id, "login_wall")

    got = run_until(core, 0.0, 600.0, answer)
    sessions = [c for _, c in got if c.kind == "session"]
    assert len(sessions) == 6, "fleet cap 6 per 10 min"
    got = run_until(core, 600.0, 4000.0, answer)
    per = {}
    for _, c in got:
        if c.kind == "session":
            per[c.account] = per.get(c.account, 0) + 1
    assert per and max(per.values()) <= 3 + 1


def test_a_session_live_starts_with_the_session():
    core = make({"h1": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "login_wall"))
    (s,) = calls(core.step(5.0, Tick()))
    assert s.kind == "session"
    (start,) = [a for a in core.step(5.0, Answer(s.call_id, "room", live=True, room_id="r"))
                if isinstance(a, Start)]
    assert start.use_session


# --- the watch-list --------------------------------------------------------


def test_a_new_interval_applies_from_the_next_read_and_removal_drops_the_account():
    core = make({"h1": HOT, "c1": COLD})
    run_until(core, 0.0, 10.0)
    core.step(10.0, Watchlist({"h1": COLD}))
    got = run_until(core, 10.0, 3000.0)
    assert {c.account for _, c in got} == {"h1"}
    assert got[0][0] == pytest.approx(1202.5)


def test_blind_lists_accounts_with_no_clean_answer_in_three_intervals():
    core = make({"h1": HOT, "h2": HOT})

    # "error", not "refused": a refusal also pauses everyone else.
    def answer(c):
        return Answer(c.call_id, "error" if c.account == "h2" else "no_room")

    run_until(core, 0.0, 1200.0, answer)
    assert core.blind(1200.0) == ["h2"]


# --- review round 1 (2026-12-13) -------------------------------------------


def test_a_long_live_does_not_make_the_account_blind_when_it_ends():
    # blind() measured from the answer that found the live, so every live
    # longer than 3 intervals reported its account blind at the end.
    core = make({"h1": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(2.5, Answer(c.call_id, "room", live=True, room_id="r"))
    core.step(2400.0, RecorderEnded("h1"))
    assert core.blind(2401.0) == []


def test_the_direct_lookup_after_a_tikrec_failure_is_not_a_lost_room_id():
    # Only rule 6's direct lookup (the signer said "no room id") may count;
    # the lookup queued by a tikrec failure found ids too and re-tripped the
    # breaker with no real loss.
    core = make({f"h{i}": HOT for i in range(4)}, params=Params(pacer_s=0.1))
    out = []
    for t in (2.5, 2.6, 2.7, 2.8):
        out += calls(core.step(t, Tick()))
    for c in out:
        core.step(3.0, Answer(c.call_id, "tikrec_fail"))
    directs = []
    now = 3.0
    while len(directs) < 4:
        now = core.next_wake(now)
        directs += calls(core.step(now, Tick()))
    for d in directs:
        core.step(now, Answer(d.call_id, "room", live=False))
    assert core.direct_until == pytest.approx(603.0), "false lost ids re-tripped it"




def test_an_old_answer_does_not_touch_a_re_added_account():
    core = make({"h1": HOT, "h2": HOT}, params=Params(pacer_s=0.1))
    (old,) = calls(core.step(2.5, Tick()))
    assert old.account == "h1"
    core.step(2.6, Watchlist({"h2": HOT}))
    core.step(2.7, Watchlist({"h1": HOT, "h2": HOT}))
    new = []
    for t in (2.8, 2.9):
        new += [c for c in calls(core.step(t, Tick())) if c.account == "h1"]
    assert len(new) == 1
    core.step(3.0, Answer(old.call_id, "no_room"))
    assert core.acc["h1"].in_flight, "the old answer cleared the new call's flight"
    assert [c for c in calls(core.step(3.1, Tick())) if c.account == "h1"] == []


def test_an_unknown_outcome_raises_and_changes_nothing():
    core = make({"h1": HOT})
    (c,) = calls(core.step(2.5, Tick()))
    core.step(3.0, Answer(c.call_id, "refused"))
    (probe,) = calls(core.step(13.0, Tick()))
    with pytest.raises(ValueError):
        core.step(13.5, Answer(probe.call_id, "timeout"))
    assert probe.call_id in core.flights, "the flight was dropped: the account and the probe hang"
    core.step(14.0, Answer(probe.call_id, "no_room"))  # the worker's retry
    assert core.paused_until is None


# --- the saved breaker (review rounds 2-4) ----------------------------------
# Rounds 1-4 tried to carry the red timer across restarts; each try made new
# false or lost pages. The rule now: restore the step, probe first, and count
# red from the restart.


def test_a_pause_still_running_at_restart_is_obeyed_with_its_step():
    core = make({"h1": HOT}, now=10_000.0, saved=(10_030.0, 2))
    (probe,) = calls(core.step(core.next_wake(10_000.0), Tick()))
    assert probe.probe and core.step_n == 2
    core.step(10_031.0, Answer(probe.call_id, "refused"))
    assert core.paused_until == pytest.approx(10_031.0 + 60.0), "step 3 → the 60 s ceiling"


def test_a_pause_that_ended_while_down_keeps_its_step_and_probes_first():
    # Round 5: dropping an ended pause also dropped its step, so a crash loop
    # faster than the pause sent one refused call per restart, never doubling.
    core = make({"h1": HOT, "h2": HOT}, now=50_000.0, saved=(49_990.0, 1))
    (c,) = calls(core.step(50_002.5, Tick()))
    assert c.probe
    core.step(50_003.0, Answer(c.call_id, "refused"))
    assert core.step_n == 2 and core.paused_until == pytest.approx(50_043.0)


def test_a_restored_breaker_does_not_page_red_at_once():
    core = make({"h1": HOT}, now=50_000.0, saved=(14_000.0, 3))
    acts = core.step(50_002.5, Tick())
    assert not [a for a in acts if isinstance(a, Warn)]
    (c,) = calls(acts)
    assert not [a for a in core.step(50_003.0, Answer(c.call_id, "no_room"))
                if isinstance(a, Warn)]


def test_red_counts_from_the_restart_not_from_before_it():
    core = make({"h1": HOT}, now=10_000.0, saved=(10_030.0, 2))
    now, warned = 10_000.0, []
    while now < 10_000.0 + 3700:
        now = core.next_wake(now)
        acts = core.step(now, Tick())
        warned += [(t, a.code) for t, a in ((now, a) for a in acts) if isinstance(a, Warn)]
        for c in calls(acts):
            core.step(now, Answer(c.call_id, "error"))
    assert [w for _t, w in warned] == ["breaker_red"]
    assert warned[0][0] >= 10_000.0 + 3600
