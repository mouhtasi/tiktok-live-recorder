"""
tiktak §150 Plan A, build step 3: the supervisor in watcher mode.

The monitor-per-account supervisor (`core/supervisor.py`) stays as it is for
`-watcher` off. In watcher mode this one owns two kinds of process:

* **one watcher** (`core/watcher.py`), the only process that asks TikTok
  whether an account is live. Restarted with back-off when it dies or its
  heartbeat stops. 🚨 Red after `red_restarts` restarts in an hour: the
  watcher's own breaker red counts from each restart, so a crash loop shows
  nowhere else (owed item (a));
* **one recorder per live account**, started on the watcher's "start @x".
  🚨 Never two (§29: two processes double-write one file): a second start
  while @x records does nothing. The supervisor, not the watcher, owns them,
  so a watcher restart cuts no live; the new watcher hears first which
  accounts are recording (rule 8).

Stop-now, the stuck-recorder end (§94) and the health file stay; the health
file keeps every old field, with the watcher's meanings, so tiktak's readers
keep working until they learn the new `watcher` block.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from collections import deque

from core.supervisor import (
    BACKOFF_BASE_SECONDS,
    BACKOFF_MAX_SECONDS,
    FAST_EXIT_SECONDS,
    ReconcileResult,
    RecorderSupervisor,
)
from utils.logger_manager import logger

# The watcher sends one every 5 s from its core thread; a core thread stuck
# this long is a hang (§94's lesson: alive is not working).
HEARTBEAT_TIMEOUT_S = 90
# Owed item (a). Five restarts in an hour is a loop, not bad luck: a healthy
# watcher has no reason to exit at all.
RED_RESTARTS_PER_HOUR = 5
HOUR_S = 3600.0
WATCHER = "(watcher)"
# The supervisor sends "recording" right after the start, so a watcher still
# not ready after this long lost it, or cannot read the watch-list.
NOT_READY_RED_S = 60


class ProcessWatcher:
    """Handle for the watcher process and the supervisor's end of its pipe."""

    def __init__(self, proc, conn):
        self.proc = proc
        self.conn = conn

    @classmethod
    def start(cls, target, args=(), name="tiktok-live-recorder[watcher]"):
        parent, child = multiprocessing.Pipe(duplex=True)
        proc = multiprocessing.Process(target=target, args=(child, *args), name=name)
        proc.start()
        child.close()  # else the pipe never reads EOF when the watcher dies
        return cls(proc, parent)

    def is_alive(self):
        return self.proc.is_alive()

    @property
    def pid(self):
        return self.proc.pid

    @property
    def exitcode(self):
        return self.proc.exitcode

    def send(self, msg):
        self.conn.send(msg)

    def poll(self, timeout=0):
        return self.conn.poll(timeout)

    def recv(self):
        return self.conn.recv()

    def terminate(self):
        self.proc.terminate()

    def kill(self):
        self.proc.kill()

    def join(self, timeout=None):
        self.proc.join(timeout)
        if not self.proc.is_alive():
            try:
                self.conn.close()
            except OSError:
                pass


class WatcherSupervisor(RecorderSupervisor):
    def __init__(
        self,
        watchlist_path,
        spawn_watcher,
        spawn_recorder,
        stop_now_path=None,
        poll_interval: int = 5,
        *,
        health_path=None,
        heartbeat_timeout_s: float = HEARTBEAT_TIMEOUT_S,
        red_restarts: int = RED_RESTARTS_PER_HOUR,
        fast_exit_seconds: int = FAST_EXIT_SECONDS,
        backoff_base: int = BACKOFF_BASE_SECONDS,
        backoff_max: int = BACKOFF_MAX_SECONDS,
        now=time.monotonic,
        wall=time.time,
        jitter=None,
    ):
        super().__init__(
            watchlist_path,
            spawn_worker=None,
            stop_now_path=stop_now_path,
            poll_interval=poll_interval,
            fast_exit_seconds=fast_exit_seconds,
            backoff_base=backoff_base,
            backoff_max=backoff_max,
            health_path=health_path,
            now=now,
            jitter=jitter,
            wall=wall,
        )
        self.spawn_watcher = spawn_watcher
        self.spawn_recorder = spawn_recorder
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.red_restarts = red_restarts
        # self.workers (from the base class) holds the recorders, so §94's
        # stuck end and stop-now work on them unchanged.
        self.watcher = None
        self._watcher_started_at: float | None = None
        self._watcher_ever_started = False
        self._watcher_ended = False  # we terminated it for a missed heartbeat
        self._watcher_strikes = 0
        self._watcher_retry_at: float | None = None
        self._eof = False
        self._heartbeat: dict | None = None
        self._heartbeat_at: float | None = None
        self._restarts: deque = deque()
        self._restarts_total = 0
        self._watcher_deaths = 0
        self._hangs_total = 0
        self._recorder_crashes = 0
        self._desired: list[str] | None = None

    # ── messages from the watcher ─────────────────────────────────────────────

    def handle_message(self, msg) -> None:
        kind = msg[0] if msg else None
        if kind == "heartbeat":
            self._heartbeat = msg[1]
            self._heartbeat_at = self._now()
        elif kind == "start":
            self._start_recorder(msg[1], msg[2], bool(msg[3]))
        else:
            logger.warning(f"[!] Unknown message from the watcher: {msg!r}")

    def drain(self, timeout: float) -> None:
        """Wait up to `timeout` for the watcher's messages and handle them all."""
        w = self.watcher
        if w is None or self._eof:
            time.sleep(timeout)
            return
        while True:
            try:
                if not w.poll(timeout):
                    return
                msg = w.recv()
            except (EOFError, OSError):
                # The watcher is gone; the next pass restarts it. Until then a
                # closed pipe polls ready at once, so stop reading it.
                self._eof = True
                return
            # 🚨 Apart from the pipe's own errors: an OSError in a handler read
            # as EOF here once, and a healthy watcher went unread until its
            # heartbeat timed out (review 12-14).
            try:
                self.handle_message(msg)
            except Exception:
                logger.error(f"[!] Could not handle {msg!r} from the watcher", exc_info=True)
            timeout = 0

    def _read_desired(self) -> list[str] | None:
        """As the base class, and a ValueError (a non-UTF-8 byte) is no
        instruction too: it escaped the pass and lost a start (review 12-14)."""
        try:
            return super()._read_desired()
        except ValueError as e:
            logger.warning(f"[!] Watch-list {self.watchlist_path} unreadable ({e}) — "
                           "keeping the last good read")
            return None

    def last_heartbeat(self) -> dict | None:
        return self._heartbeat

    def request_reload(self) -> None:
        """SIGHUP: the watcher re-reads the watch-list now."""
        self._send_watcher(("reload",))

    def _send_watcher(self, msg) -> None:
        if self.watcher is None:
            return
        try:
            self.watcher.send(msg)
        except (OSError, ValueError):
            # Dying: the next pass restarts it, and rule 8's list covers
            # whatever it missed.
            pass

    # ── recorders ─────────────────────────────────────────────────────────────

    def _start_recorder(self, user, room_id, use_session) -> None:
        """🚨 Every failure answers "ended": the watcher marked @user
        recording when it sent the start, and without an answer it never
        polls @user again (review 12-14: only a spawn failure answered)."""
        try:
            self._try_start_recorder(user, room_id, use_session)
        except Exception:
            logger.error(f"[!] Could not start a recorder for @{user}", exc_info=True)
            if user not in self.workers:
                self._send_watcher(("ended", user))

    def _try_start_recorder(self, user, room_id, use_session) -> None:
        worker = self.workers.get(user)
        if worker is not None:
            if worker.is_alive():
                logger.info(f"@{user} already has a recorder — a second start does nothing (§29)")
                return
            # Ended, not yet reaped. Reap it without "ended": the watcher
            # marked @user recording at this start, and an "ended" for the old
            # recorder would undo that and poll a live account.
            self._reap_recorder(user, worker, report=False)
        # Read now, not the last pass's copy: the watcher may have read a
        # newer file that added @user.
        desired = self._read_desired()
        if desired is not None and user not in desired:
            logger.warning(f"[!] Start for @{user}, who is not on the watch-list — no recorder")
            self._send_watcher(("ended", user))
            return
        logger.info(f"Starting recorder for @{user} (room {room_id}"
                    f"{', with the owner session' if use_session else ''})")
        self.workers[user] = self.spawn_recorder(user, room_id, use_session)
        self._spawned_at[user] = self._now()

    def _reap_recorder(self, user, worker, report=True) -> None:
        worker.join(timeout=5)
        del self.workers[user]
        self._spawned_at.pop(user, None)
        self._stopping.discard(user)
        was_stuck = user in self._killed_stuck
        self._killed_stuck.discard(user)
        code = getattr(worker, "exitcode", 0)
        if not was_stuck and code not in (0, None):
            self._recorder_crashes += 1
            logger.warning(f"[!] Recorder for @{user} exited with code {code}")
        else:
            logger.info(f"Recorder for @{user} ended")
        if report:
            self._send_watcher(("ended", user))

    # ── the pass ──────────────────────────────────────────────────────────────

    def reconcile(self) -> ReconcileResult:
        result = ReconcileResult()
        for user in self._consume_stop_now():
            worker = self.workers.get(user)
            if worker is None or not worker.is_alive():
                logger.warning(f"[!] Force-stop for @{user}, who is not recording — ignoring.")
                continue
            logger.info(f"Force-stopping the current recording for @{user}")
            worker.stop_recording_now()

        desired = self._read_desired()
        if desired is not None:
            self._desired = desired

        self._end_stuck_workers()
        for user, worker in list(self.workers.items()):
            if not worker.is_alive():
                self._reap_recorder(user, worker)
                result.reaped.append(user)

        self._tend_watcher(self._now(), result)
        self._write_health(result, self._desired or [])
        return result

    def _tend_watcher(self, now, result) -> None:
        w = self.watcher
        if w is not None and not w.is_alive():
            w.join(timeout=5)
            lifetime = now - (self._watcher_started_at or now)
            hung = self._watcher_ended
            self.watcher = None
            self._heartbeat = self._heartbeat_at = None
            self._watcher_ended = False
            if not hung:  # a hang was counted when we ended it
                self._watcher_deaths += 1
                logger.warning(f"[!] The watcher died after {lifetime:.0f}s "
                               f"(exit {getattr(w, 'exitcode', None)})")
            if lifetime < self.fast_exit_seconds:
                self._watcher_strikes += 1
                delay = self._backoff_delay(self._watcher_strikes)
                self._watcher_retry_at = now + delay
                logger.warning(f"[!] The watcher exited within {self.fast_exit_seconds}s "
                               f"(strike {self._watcher_strikes}) — next start in {delay:.0f}s")
            else:
                self._watcher_strikes = 0
                self._watcher_retry_at = None
        elif w is not None:
            last = self._heartbeat_at if self._heartbeat_at is not None else self._watcher_started_at
            if now - last <= self.heartbeat_timeout_s:
                return
            if self._watcher_ended:
                w.kill()  # ended and still here: SIGKILL, no second count
                return
            logger.warning(f"[!] No heartbeat from the watcher for {now - last:.0f}s — "
                           "ending it so it can be replaced")
            w.terminate()
            self._watcher_ended = True
            self._hangs_total += 1
            return

        if self._watcher_retry_at is not None and now < self._watcher_retry_at:
            return
        self._watcher_retry_at = None
        try:
            self.watcher = self.spawn_watcher()
        except Exception:
            self._watcher_strikes += 1
            self._watcher_retry_at = now + self._backoff_delay(self._watcher_strikes)
            logger.error("[!] Could not start the watcher", exc_info=True)
            return
        self._eof = False
        self._watcher_started_at = now
        if self._watcher_ever_started:
            self._restarts.append(now)
            self._restarts_total += 1
            result.respawned.append(WATCHER)
        else:
            result.spawned.append(WATCHER)
        self._watcher_ever_started = True
        live = sorted(u for u, r in self.workers.items() if r.is_alive())
        self._send_watcher(("recording", live))
        logger.info(f"Started the watcher (pid {getattr(self.watcher, 'pid', None)}); "
                    f"{len(live)} recorders running")

    # ── telemetry ─────────────────────────────────────────────────────────────

    def health(self, desired) -> dict:
        now = self._now()
        while self._restarts and self._restarts[0] <= now - HOUR_S:
            self._restarts.popleft()
        w = self.watcher
        alive = w is not None and w.is_alive()
        last = self._heartbeat_at if self._heartbeat_at is not None else self._watcher_started_at
        age = None if (w is None or last is None) else now - last
        fresh = (alive and not self._watcher_ended and age is not None
                 and age <= self.heartbeat_timeout_s)
        hb = self._heartbeat if fresh else None
        # 🚨 A watcher that never heard "recording" (rule 8) heartbeats and
        # polls nothing: its accounts must not count as watched (/verify 2(a)).
        ready = bool(hb.get("ready")) if hb else False
        red = []
        if len(self._restarts) >= self.red_restarts:
            red.append("restarts")
        if not fresh:
            red.append("down")
        elif not ready and now - (self._watcher_started_at or now) > NOT_READY_RED_S:
            red.append("not_ready")
        if hb and (hb.get("breaker") or {}).get("red"):
            red.append("breaker")
        retry_in = (None if self._watcher_retry_at is None
                    else round(max(0.0, self._watcher_retry_at - now), 1))
        # The names tiktak checks against its DB, by monitors_alive's rule: a
        # stale or not-ready watcher covers nobody ([]). A heartbeat with no
        # names (an older watcher) is unknown (None), never [] — that would
        # read every account as a gap. One copy only: taken out of `heartbeat`.
        watching = []
        if ready:
            names = hb.get("watching")
            watching = sorted(map(str, names)) if isinstance(names, list) else None
        if hb is not None:
            hb = {k: v for k, v in hb.items() if k != "watching"}
        return {
            # The monitor-mode fields, with the watcher's meanings:
            "ts": self._wall(),
            "watched": len(desired),
            # accounts a live, heartbeating watcher covers; 0 when it is down
            "monitors_alive": int(hb.get("accounts", 0)) if ready else 0,
            "respawns_total": self._restarts_total,
            "deaths_total": self._watcher_deaths + self._recorder_crashes,
            "backing_off": {},
            "queued": 0,
            "stuck_total": self._stuck_total,
            "stuck_recent": self._stuck_recent,
            "blind": list(hb.get("blind", [])) if hb else [],
            # New in watcher mode:
            "mode": "watcher",
            "watching": watching,
            "recorders": sorted(u for u, r in self.workers.items() if r.is_alive()),
            "watcher": {
                "alive": alive,
                "pid": getattr(w, "pid", None) if w is not None else None,
                "heartbeat_age_s": None if age is None else round(age, 1),
                "restarts_last_hour": len(self._restarts),
                "restarts_total": self._restarts_total,
                "deaths_total": self._watcher_deaths,
                "hangs_total": self._hangs_total,
                "recorder_crashes_total": self._recorder_crashes,
                "retry_in_s": retry_in,
                "red": red,
                "heartbeat": hb,
            },
        }

    def _write_health(self, result, desired) -> None:
        if self.health_path is None:
            return
        try:
            tmp = self.health_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.health(desired)))
            tmp.replace(self.health_path)
        except Exception as e:
            logger.warning(f"[!] Could not write health file {self.health_path}: {e}")

    # ── the loop ──────────────────────────────────────────────────────────────

    def run_forever(self, reload_event=None) -> None:
        """A pass every `poll_interval`; the watcher's messages in between, at
        once (a "start" must not wait for the next pass)."""
        next_pass = self._now()
        while True:
            if self._now() >= next_pass:
                try:
                    result = self.reconcile()
                    if not result.is_noop():
                        logger.info(f"Reconciled: +{result.spawned} "
                                    f"respawned={result.respawned} reaped={result.reaped}")
                except Exception:
                    logger.error("Error in supervisor reconcile pass", exc_info=True)
                next_pass = self._now() + self.poll_interval
            if reload_event is not None and reload_event.is_set():
                reload_event.clear()
                self.request_reload()
            try:
                self.drain(min(1.0, max(0.0, next_pass - self._now())))
            except Exception:
                logger.error("Error reading from the watcher", exc_info=True)
                time.sleep(1)
            if self._eof:
                next_pass = min(next_pass, self._now() + 0.5)

    def stop_all(self) -> None:
        w = self.watcher
        if w is not None:
            try:
                w.terminate()
                w.join(timeout=5)
            except Exception:
                pass
        for user, worker in self.workers.items():
            worker.request_stop()
            self._stopping.add(user)
