"""
tiktak §150, build step 1: "the cut" — fewer direct api-live lookups.

Since 2026-12-11 TikTok refuses ~19 % of our `api-live` lookups, and the odds
follow our own `api-live` calls in the previous ~30 s. §30's fallback sends a
second, *direct* lookup after every signed answer that has no room id: 9–10k a
day, 27–30 % of all `api-live` calls. In 14 days (11-29 → 12-13) it found a room
id 8 times, each a one-poll miss on an account that had an id on every other
poll, and none near a live. 127 accounts never carry a room id at all.

Rule 6: after a signed "no room id", go direct only if the account's previous
answer had one — not "ever had one": @310's id vanished for good after its live.
Plus a 6-h direct timer per account, because today's monitors have no tikrec
breaker yet (Plan A's rule 5): a signer that answers "no room id" for everybody
must still be caught.

The switch is the watch-list line `#@ liveness <level>`: 0 is today (always
direct), 1 is the cut. tiktak writes it per UTC hour for the ABAB experiment.

🚨 Failure modes pinned here:
- the first poll after a restart fires the direct call for 127 never-room
  accounts (replay F: the 600 s spread's max 16 per 30 s becomes 30);
- the 6-h timers all fire together after a restart (127 calls at once) — hence
  the random seed;
- a refusal (WAF) is not an answer, so it must not change "previous";
- a tikrec failure (§30) must still go direct at every level;
- a missing or garbled switch must mean today's behaviour, never the cut.
"""

import json
from unittest.mock import Mock

import pytest

from core.supervisor import read_watchlist_entries, read_watchlist_switches
from core.tiktok_api import TikTokAPI
from core.tiktok_recorder import TikTokRecorder
from utils.custom_exceptions import UserLiveError

SIGN_URL = "https://tikrec.com/tiktok/room/api/sign"
SIGNED_PATH = "/api-live/user/room/?signed=1&_signature=abc"
DIRECT_URL = "https://www.tiktok.com/api-live/user/room/"
SIX_H = 6 * 3600


class _Resp:
    def __init__(self, payload=None, text=None, status=200):
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)
        self.status_code = status

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _room(room_id):
    return {"data": {"user": {"roomId": room_id} if room_id else {}}}


class _FakeTikTok:
    """Routes the signer, the signed fetch and the direct call by URL.

    `signed` is what the signed fetch answers next: a room id, None, "waf", or
    "tikrec-down" (the signer itself fails, §30's path).
    """

    def __init__(self):
        self.signed = None
        self.direct = None
        self.direct_calls = 0

    def get(self, url, **kwargs):
        if url.startswith(SIGN_URL):
            if self.signed == "tikrec-down":
                raise OSError("connection refused")
            return _Resp({"signed_path": SIGNED_PATH})
        if "signed=1" in url:
            if self.signed == "waf":
                return _Resp(text="<html>Please wait...</html>")
            return _Resp(_room(self.signed))
        if url.startswith(DIRECT_URL):
            self.direct_calls += 1
            return _Resp(_room(self.direct))
        raise AssertionError(f"unexpected request to {url}")


def _api(fake):
    api = TikTokAPI.__new__(TikTokAPI)
    api.BASE_URL = "https://www.tiktok.com"
    api.WEBCAST_URL = "https://webcast.tiktok.com"
    api.API_URL = DIRECT_URL
    api.EULER_API = "https://tiktok.eulerstream.com"
    api.TIKREC_API = "https://tikrec.com"
    api._events_file = None
    api.http_client = Mock()
    api.http_client.get.side_effect = fake.get
    return api


def _recorder(tmp_path, switch_line="#@ liveness 1", since_direct=0.0):
    """A monitor as __init__ leaves it, `since_direct` seconds after its last
    direct call (0 = just made one, so the timer is not due)."""
    lines = ([switch_line] if switch_line is not None else []) + ["alice 20"]
    (tmp_path / "users.txt").write_text("\n".join(lines) + "\n")
    fake = _FakeTikTok()
    rec = TikTokRecorder.__new__(TikTokRecorder)
    rec.user = "alice"
    rec.room_id = None
    rec.watchlist_path = tmp_path / "users.txt"
    rec.tiktok = _api(fake)
    rec._prev_had_room = False
    rec._last_direct = _now() - since_direct
    return rec, fake


def _now():
    import time
    return time.monotonic()


# --- the switch line ---------------------------------------------------------


def test_switch_lines_are_read_and_accounts_ignore_them(tmp_path):
    path = tmp_path / "users.txt"
    path.write_text("#@ liveness 1\n# a plain comment\nalice 20\n#@ other x\n")

    assert read_watchlist_switches(path) == {"liveness": "1", "other": "x"}
    # The account parser — the one an old fork also runs — never sees a switch.
    assert [e.username for e in read_watchlist_entries(path)] == ["alice"]


@pytest.mark.parametrize("line", [None, "#@ liveness", "#@ liveness two",
                                  "#@ liveness -1", "# liveness 1"])
def test_no_usable_switch_means_level_zero(tmp_path, line):
    """No instruction is today's behaviour: a signed "no room id" still goes
    direct. The cut is never what a broken writer gets."""
    rec, fake = _recorder(tmp_path, switch_line=line, since_direct=0)
    fake.signed, fake.direct = None, None

    rec._resolve_room_id()

    assert rec._liveness_level() == 0
    assert fake.direct_calls == 1


def test_an_unreadable_watchlist_means_level_zero(tmp_path):
    rec, fake = _recorder(tmp_path)
    rec.watchlist_path = tmp_path / "gone.txt"

    assert rec._liveness_level() == 0


# --- rule 6 at level 1 -------------------------------------------------------


def test_level_1_skips_direct_when_the_previous_answer_had_no_room(tmp_path):
    rec, fake = _recorder(tmp_path)
    fake.signed = None

    assert rec._resolve_room_id() is None
    assert fake.direct_calls == 0


def test_level_1_goes_direct_when_the_previous_answer_had_a_room(tmp_path):
    """The one-poll miss: an account with an id on every poll loses it once."""
    rec, fake = _recorder(tmp_path)
    fake.signed = "7000"
    assert rec._resolve_room_id() == "7000"

    fake.signed, fake.direct = None, "7000"
    assert rec._resolve_room_id() == "7000"
    assert fake.direct_calls == 1


def test_an_id_that_vanishes_for_good_costs_one_direct_call(tmp_path):
    """@310: an id to 12-08, none on every poll from 12-09. "Previous", not
    "ever": one direct call, then the cut holds."""
    rec, fake = _recorder(tmp_path)
    fake.signed = "7000"
    rec._resolve_room_id()

    fake.signed, fake.direct = None, None
    for _ in range(5):
        rec._resolve_room_id()

    assert fake.direct_calls == 1


def test_a_refusal_leaves_the_previous_answer_alone(tmp_path):
    rec, fake = _recorder(tmp_path)
    fake.signed = "7000"
    rec._resolve_room_id()

    fake.signed = "waf"
    with pytest.raises(UserLiveError):
        rec._resolve_room_id()

    fake.signed, fake.direct = None, "7000"
    rec._resolve_room_id()
    assert fake.direct_calls == 1


def test_a_tikrec_failure_still_goes_direct_at_level_1(tmp_path):
    """§30: the signer down is the case the direct path exists for."""
    rec, fake = _recorder(tmp_path)
    fake.signed, fake.direct = "tikrec-down", None

    rec._resolve_room_id()

    assert fake.direct_calls == 1


def test_signed_answer_with_a_room_makes_no_direct_call(tmp_path):
    rec, fake = _recorder(tmp_path, since_direct=SIX_H + 1)
    fake.signed = "7000"

    rec._resolve_room_id()

    assert fake.direct_calls == 0


# --- the 6-h direct timer ----------------------------------------------------


def test_the_timer_sends_one_direct_call_every_six_hours(tmp_path):
    """Without a tikrec breaker, the timer is what catches a signer that
    answers "no room id" for everybody (§30's other failure)."""
    rec, fake = _recorder(tmp_path, since_direct=SIX_H + 1)
    fake.signed, fake.direct = None, None

    rec._resolve_room_id()
    rec._resolve_room_id()

    assert fake.direct_calls == 1


def test_a_level_0_direct_call_uses_up_a_due_timer(tmp_path):
    """Review round 1: the experiment alternates level 0 and 1 by the hour. If
    a level-0 direct call left the timer alone, every timer that fell due in a
    level-0 hour would fire together at the next level-1 hour's first polls —
    a herd at the start of each treated hour, and a biased arm."""
    rec, fake = _recorder(tmp_path, switch_line="#@ liveness 0", since_direct=SIX_H + 1)
    fake.signed, fake.direct = None, None
    rec._resolve_room_id()
    assert fake.direct_calls == 1

    (tmp_path / "users.txt").write_text("#@ liveness 1\nalice 20\n")
    rec._resolve_room_id()

    assert fake.direct_calls == 1


def _age(rec):
    return _now() - rec._last_direct


def test_a_level_0_poll_keeps_the_timer_phase(tmp_path):
    """Review round 2: restamping to "now" at level 0 put every timer on its
    poll slot at the first poll after a start, and a later long level 1 fired
    all 202 within one interval — the herd the random seed exists to prevent.
    The timer moves by whole periods only."""
    rec, fake = _recorder(tmp_path, switch_line="#@ liveness 0", since_direct=SIX_H + 1800)
    fake.signed = None
    rec._resolve_room_id()

    assert 1790 <= _age(rec) <= 1810


def test_a_level_0_poll_before_the_period_leaves_the_seed_alone(tmp_path):
    rec, fake = _recorder(tmp_path, switch_line="#@ liveness 0", since_direct=3 * 3600)
    fake.signed = None
    rec._resolve_room_id()

    assert 3 * 3600 - 10 <= _age(rec) <= 3 * 3600 + 10


def test_the_level_1_timer_keeps_its_phase_too(tmp_path):
    """Review round 2's other half: the level-1 arm must make its timer calls
    at the steady rate, about one per account per 6 h on the seed's grid."""
    rec, fake = _recorder(tmp_path, since_direct=SIX_H + 1800)
    fake.signed = None
    rec._resolve_room_id()

    assert fake.direct_calls == 1
    assert 1790 <= _age(rec) <= 1810


def test_the_timer_is_not_due_before_six_hours(tmp_path):
    rec, fake = _recorder(tmp_path, since_direct=SIX_H - 60)
    fake.signed = None

    rec._resolve_room_id()

    assert fake.direct_calls == 0


# --- a monitor's start -------------------------------------------------------


def _fresh_monitor(tmp_path):
    from utils.recorder_config import RecorderConfig

    (tmp_path / "users.txt").write_text("#@ liveness 1\nalice 20\n")
    rec = TikTokRecorder(RecorderConfig(
        mode=None, user="alice", cookies={},
        watchlist_path=tmp_path / "users.txt",
    ))
    fake = _FakeTikTok()
    rec.tiktok = _api(fake)
    return rec, fake


def test_the_first_poll_after_a_start_makes_no_direct_call(tmp_path):
    """Replay F: with a direct call on the first poll for the 127 never-room
    accounts, the 600 s start-up volley peaks at 30 calls per 30 s, not 16."""
    for _ in range(50):
        rec, fake = _fresh_monitor(tmp_path)
        fake.signed = None
        rec._resolve_room_id()
        assert fake.direct_calls == 0


def test_the_timer_seed_spreads_over_six_hours(tmp_path):
    """Seeded at start minus a random part of 6 h, so the fleet's first timer
    calls spread over 6 h instead of landing together 6 h after a restart."""
    ages = []
    for _ in range(200):
        rec, _ = _fresh_monitor(tmp_path)
        ages.append(_now() - rec._last_direct)

    assert all(0 <= a <= SIX_H + 1 for a in ages)
    # Spread, not a constant: both halves of the window are used.
    assert min(ages) < SIX_H / 2 < max(ages)
