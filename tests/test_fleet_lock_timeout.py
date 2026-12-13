"""
tiktak §150 step 1: the fleet session lock must not hang a monitor forever.

§140's fleet-wide session cap is a `multiprocessing.Array` whose lock every
monitor takes. A process killed while it holds the lock (the §94 stuck-monitor
kill, an OOM kill, a SIGKILL from the supervisor) never releases it: the
semaphore stays taken. With `with fleet.get_lock():` the next monitor to hit a
login-walled live blocks for good, and so does every one after it — the same
stuck-lock hazard a shared pacer would have had.

🚨 Why a real process and a real SIGKILL: a fake lock that "times out" proves
only that our code calls `acquire(timeout=...)`. The claim is that a lock left
by a dead holder is survived, and only a dead holder shows that.
"""

import multiprocessing
import os
import signal
import threading
import time

import pytest

from core.tiktok_recorder import TikTokRecorder

ctx = multiprocessing.get_context("fork")


def _hold_and_wait(fleet, ready):
    fleet.get_lock().acquire()
    ready.set()
    time.sleep(60)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_lock_left_by_a_killed_monitor_does_not_hang_the_next():
    fleet = ctx.Array("d", 2)
    ready = ctx.Event()
    holder = ctx.Process(target=_hold_and_wait, args=(fleet, ready))
    holder.start()
    assert ready.wait(10), "the holder never took the lock"
    os.kill(holder.pid, signal.SIGKILL)
    holder.join(10)
    assert holder.exitcode == -signal.SIGKILL

    rec = TikTokRecorder.__new__(TikTokRecorder)
    rec.user = "alice"
    rec._fleet_session = fleet
    result = {}

    def call():
        start = time.monotonic()
        result["allowed"] = rec._fleet_allows_session()
        result["seconds"] = time.monotonic() - start

    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(5)

    assert not t.is_alive(), "the monitor hung on a lock whose holder is dead"
    # Fails open, like every other fault in this guard: a stuck lock must not
    # cost a real login-walled live. The per-monitor strikes still bound it.
    assert result["allowed"] is True
    assert result["seconds"] < 3


def test_a_free_lock_still_counts_the_fleet_budget():
    fleet = ctx.Array("d", 2)
    rec = TikTokRecorder.__new__(TikTokRecorder)
    rec.user = "alice"
    rec._fleet_session = fleet

    allowed = [rec._fleet_allows_session() for _ in range(8)]

    assert allowed == [True] * TikTokRecorder.FLEET_SESSION_RETRY_BUDGET + [False] * (
        8 - TikTokRecorder.FLEET_SESSION_RETRY_BUDGET
    )
