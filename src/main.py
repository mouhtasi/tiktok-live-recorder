import sys
import os
import multiprocessing

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


PROC_TITLE_PREFIX = "tiktok-live-recorder"

# Imported by the forkserver before any monitor is forked (tiktak §56).
FORKSERVER_PRELOAD = "utils.forkserver_preload"


def _preload_forkserver(logger):
    """Have the forkserver import the recorder once, for every monitor to share.

    Must run before the first Process.start(), which is what launches the
    forkserver; a preload set after that is silently ignored. Under any other
    start method (fork on Python < 3.14, spawn on macOS) there is no forkserver
    and this does nothing — the monitors then behave exactly as before.
    """
    method = multiprocessing.get_start_method()
    if method != "forkserver":
        logger.info(f"Start method is {method}; no forkserver preload")
        return False
    # The call replaces the list; '__main__' is the stdlib's default entry.
    multiprocessing.set_forkserver_preload(["__main__", FORKSERVER_PRELOAD])
    logger.info(f"Forkserver preloads {FORKSERVER_PRELOAD}")
    return True


def _die_with_parent():
    """End this monitor when main.py dies.

    🚨 If main.py is killed (a cgroup cap kill can pick it; tiktak 2026-10-21),
    its monitors keep recording, and tiktak's watchdog starts a new recorder
    beside them: two monitors per account. A thread waits on the parent's
    sentinel, which multiprocessing closes when main.py exits, and then
    SIGTERMs this process. Monitors have no SIGTERM handler, so that ends them
    as a unit restart does; the cut capture stays a raw `_flv` for tiktak's
    ingest sweep. A parent already gone wakes the thread at once.

    Not PR_SET_PDEATHSIG: measured on prod the same day, it never fires. A
    monitor's OS parent is the forkserver, and the forkserver hands its alive
    pipe to every child, so it outlives main.py while any monitor lives.
    tiktak also ends the old process group before a heal; this is the second
    layer.
    """
    import signal
    import threading
    from multiprocessing.connection import wait

    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch():
        wait([parent.sentinel])
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def record_user(config):
    _die_with_parent()

    from core.tiktok_recorder import TikTokRecorder
    from utils.logger_manager import logger, use_worker_log_file

    # Forked workers inherit the parent's command line, so without this every
    # monitor looks identical in `ps` and you cannot tell which process belongs
    # to which account — nor reliably distinguish ours from any other project's.
    _set_proc_title(f"{PROC_TITLE_PREFIX} [@{config.user}]")

    # Workers also inherit the parent's rotating file handler, all pointing at
    # one path. Rotation is a rename, so under load the ~119 monitors overwrite
    # each other's backups — on 2026-08-29 that left three 1,123-byte files
    # where the storm's evidence should have been. Own the file, or lose it.
    if config.user:
        use_worker_log_file(config.user)

    try:
        TikTokRecorder(config).run()
    except Exception as e:
        # Deliberately logs the account. This handler is the last thing a dying
        # monitor does, and a bare message gives the supervisor's respawn line
        # nothing to be correlated against.
        logger.error(f"Monitor for @{config.user} is exiting: {e}", exc_info=True)


def run_watcher(conn, settings):
    """The watcher process (tiktak §150): asks TikTok for every listed account,
    paced, and tells the supervisor whom to record. `settings` is a plain dict,
    so it crosses the forkserver."""
    _die_with_parent()

    from core.watcher import LiveLookup, Watcher
    from core.watcher_core import Params
    from utils.logger_manager import logger, use_worker_log_file

    _set_proc_title(f"{PROC_TITLE_PREFIX} [watcher]")
    use_worker_log_file("watcher", prefix="")
    look_up = LiveLookup(
        proxy=settings["proxy"],
        cookies=settings["cookies"],
        events_file=settings["events_file"],
        session_cookies_path=settings["session_cookies"],
    )
    try:
        Watcher(
            params=Params(),
            conn=conn,
            look_up=look_up,
            watchlist_path=settings["watchlist"],
            breaker_path=settings["breaker_file"],
            default_interval_min=settings["interval_min"],
        ).run()
    except Exception as e:
        logger.error(f"The watcher is exiting: {e}", exc_info=True)
        raise SystemExit(1)


def record_live(config, room_id, use_session):
    """One recorder process for one live the watcher found (tiktak §150).
    Exit 0 after the live, or when there was nothing to record; 1 on a crash,
    which the supervisor counts."""
    _die_with_parent()

    from core.tiktok_recorder import TikTokRecorder
    from utils.logger_manager import logger, use_worker_log_file

    _set_proc_title(f"{PROC_TITLE_PREFIX} [@{config.user}]")
    use_worker_log_file(config.user)
    try:
        TikTokRecorder(config).record_found_live(room_id, use_session)
    except Exception as e:
        logger.error(f"Recorder for @{config.user} is exiting: {e}", exc_info=True)
        raise SystemExit(1)


def watcher_breaker_path(args):
    """The saved breaker's file: -watcher-state, else beside the watch-list."""
    if getattr(args, "watcher_state", None):
        return os.path.abspath(args.watcher_state)
    return os.path.join(os.path.dirname(os.path.abspath(args.watchlist)), "watcher-breaker.json")


def run_watcher_supervised(args, mode, cookies):
    """Watch-list mode with one watcher (tiktak §150, `-watcher`): the
    supervisor owns the watcher and one recorder per live account."""
    import signal
    import threading

    from core.watcher_supervisor import ProcessWatcher, WatcherSupervisor
    from utils.logger_manager import logger

    _preload_forkserver(logger)

    reload_event = threading.Event()
    signal.signal(signal.SIGHUP, lambda _signum, _frame: reload_event.set())

    settings = {
        "proxy": args.proxy,
        "cookies": cookies,
        "events_file": getattr(args, "events_file", None),
        "session_cookies": getattr(args, "session_cookies", None),
        "watchlist": os.path.abspath(args.watchlist),
        "breaker_file": watcher_breaker_path(args),
        "interval_min": args.automatic_interval,
    }

    def spawn_watcher():
        return ProcessWatcher.start(run_watcher, (settings,),
                                    name=f"{PROC_TITLE_PREFIX}[watcher]")

    def spawn_recorder(username, room_id, use_session):
        stop_event = multiprocessing.Event()
        stop_now_event = multiprocessing.Event()
        config = _build_config(args, mode, cookies, user=username)
        config.stop_event = stop_event
        config.stop_now_event = stop_now_event
        deadline = multiprocessing.Value("d", 0.0)  # §94
        config.deadline = deadline
        proc = multiprocessing.Process(
            target=record_live, args=(config, room_id, use_session),
            name=f"{PROC_TITLE_PREFIX}[@{username}]",
        )
        proc.start()
        return _Worker(username, proc, stop_event, stop_now_event, deadline)

    supervisor = WatcherSupervisor(
        watchlist_path=args.watchlist,
        stop_now_path=args.stop_now_file,
        spawn_watcher=spawn_watcher,
        spawn_recorder=spawn_recorder,
        health_path=getattr(args, "health_file", None),
    )

    logger.info(f"Supervising watch-list {args.watchlist} with one watcher (tiktak §150); "
                f"breaker file {settings['breaker_file']}")
    try:
        supervisor.run_forever(reload_event=reload_event)
    except KeyboardInterrupt:
        print("\n[!] Ctrl-C detected — stopping the watcher; recorders finish their lives.")
        supervisor.stop_all()
        for worker in supervisor.workers.values():
            worker.join(timeout=30)


def _set_proc_title(title):
    try:
        from setproctitle import setproctitle

        setproctitle(title)
    except ImportError:
        pass  # cosmetic only — never fail a recording over a process name


def _build_config(args, mode, cookies, user=None):
    from utils.recorder_config import RecorderConfig

    return RecorderConfig(
        url=args.url,
        user=user,
        room_id=args.room_id,
        mode=mode,
        automatic_interval=args.automatic_interval,
        # Set only in watch-list mode. A monitor re-reads its own §58 poll tier
        # from this file, falling back to automatic_interval above whenever the
        # file cannot answer for it.
        watchlist_path=getattr(args, "watchlist", None),
        events_file=getattr(args, "events_file", None),
        session_cookies_path=getattr(args, "session_cookies", None),
        cookies=cookies,
        proxy=args.proxy,
        output=args.output,
        duration=args.duration,
        use_telegram=args.telegram,
        bitrate=args.bitrate,
        ffmpeg_path=args.ffmpeg_path,
    )


def run_supervised(args, mode, cookies):
    """Automatic mode driven by a watch-list file.

    Same process model as run_recordings() — one monitor process per user — but
    the parent now *supervises* instead of only join()ing: it respawns a monitor
    that died (otherwise that user is silently unmonitored until the whole
    recorder is restarted) and it adds/removes individual monitors as the
    watch-list changes, so nobody else's recording is disturbed.
    """
    import signal
    import threading

    from core.supervisor import RecorderSupervisor
    from utils.logger_manager import logger

    _preload_forkserver(logger)

    reload_event = threading.Event()

    def _on_sighup(_signum, _frame):
        # Apply a watch-list change in milliseconds rather than on the next poll.
        reload_event.set()

    signal.signal(signal.SIGHUP, _on_sighup)

    # tiktak §140: ONE budget for the owner's session across every monitor —
    # [window start, retries in it], under its lock. Each monitor bounds its own
    # retries, but an event that hit many at once (a WAF episode answering
    # 4003110 everywhere) would otherwise send the session from all of them.
    fleet_session = multiprocessing.Array("d", 2)

    def spawn(username, stagger=True):
        stop_event = multiprocessing.Event()
        stop_now_event = multiprocessing.Event()
        config = _build_config(args, mode, cookies, user=username)
        config.stop_event = stop_event
        config.stop_now_event = stop_now_event
        # The supervisor decides this: True for a batch that would otherwise
        # poll in lockstep, False for a lone respawn that has no herd to spread.
        config.stagger_first_poll = stagger
        # §94: 0.0 until the monitor makes its first promise.
        deadline = multiprocessing.Value("d", 0.0)
        config.deadline = deadline
        # tiktak §140: [polls with no clean answer, wall time of the first, reason
        # code]. Raw (no lock, no semaphore): one writer, and a torn read is
        # corrected by the next health pass.
        blind = multiprocessing.RawArray("d", 3)
        config.blind = blind
        config.fleet_session = fleet_session

        proc = multiprocessing.Process(
            target=record_user, args=(config,), name=f"{PROC_TITLE_PREFIX}[@{username}]"
        )
        proc.start()
        return _Worker(username, proc, stop_event, stop_now_event, deadline, blind)

    supervisor = RecorderSupervisor(
        watchlist_path=args.watchlist,
        stop_now_path=args.stop_now_file,
        spawn_worker=spawn,
        health_path=getattr(args, "health_file", None),
    )

    logger.info(f"Supervising watch-list {args.watchlist}")
    try:
        supervisor.run_forever(reload_event=reload_event)
    except KeyboardInterrupt:
        print("\n[!] Ctrl-C detected — asking monitors to finish and exit.")
        supervisor.stop_all()
        for worker in supervisor.workers.values():
            worker.join(timeout=30)


class _Worker:
    """Handle for one per-user monitor process.

    Stopping is cooperative, never a kill: the worker holds the output file open
    and the bytes on disk are raw FLV until convert_flv_to_mp4() runs at the end,
    so terminating it mid-stream would leave an unconverted file behind.

    The one exception is a worker past its own deadline (§94): it is writing
    nothing, so there is nothing to protect, and tiktak's ingest adopts a raw
    `_flv` capture it leaves behind (§46). `terminate()` / `kill()` exist for
    that case only.
    """

    def __init__(self, username, proc, stop_event, stop_now_event, deadline=None,
                 blind=None):
        self.username = username
        self.proc = proc
        self._stop_event = stop_event
        self._stop_now_event = stop_now_event
        self._deadline = deadline
        self._blind = blind

    def is_alive(self):
        return self.proc.is_alive()

    @property
    def exitcode(self):
        return self.proc.exitcode

    def blind_state(self):
        """The monitor's run of polls with no clean answer (§140); None when it
        is answering normally or reports nothing."""
        from core.supervisor import BLIND_REASONS

        if self._blind is None:
            return None
        polls, since, code = self._blind[0], self._blind[1], self._blind[2]
        # No lock: a reset can land between these reads. Read the count again
        # and drop a read that changed under us or has no start — the next
        # health pass, a few seconds later, gets a whole one.
        if polls < 1 or since <= 0 or self._blind[0] != polls:
            return None
        return {"polls": int(polls), "since": since,
                "reason": BLIND_REASONS.get(int(code), "no_answer")}

    def seconds_overdue(self, now):
        """How far past its promised deadline the monitor is; None if it has
        not promised anything yet."""
        if self._deadline is None or not self._deadline.value:
            return None
        return max(0.0, now - self._deadline.value)

    def terminate(self):
        self.proc.terminate()

    def kill(self):
        self.proc.kill()

    def request_stop(self):
        """Exit at the next poll boundary — finishing any recording in flight."""
        self._stop_event.set()

    def stop_recording_now(self):
        """End the current recording immediately (still flushed and converted)."""
        self._stop_now_event.set()

    def join(self, timeout=None):
        self.proc.join(timeout)

    @property
    def pid(self):
        return self.proc.pid


def run_recordings(args, mode, cookies):
    if isinstance(args.user, list):
        processes = []
        for user in args.user:
            config = _build_config(args, mode, cookies, user=user)
            p = multiprocessing.Process(target=record_user, args=(config,))
            p.start()
            processes.append(p)
        try:
            for p in processes:
                p.join()
        except KeyboardInterrupt:
            print("\n[!] Ctrl-C detected.")
            try:
                for p in processes:
                    p.join()
            except KeyboardInterrupt:
                print("\n[!] Forcefully terminating all processes.")
                for p in processes:
                    if p.is_alive():
                        p.terminate()
    else:
        config = _build_config(args, mode, cookies, user=args.user)
        record_user(config)


def main():
    from utils.args_handler import validate_and_parse_args
    from utils.utils import read_cookies
    from utils.logger_manager import logger
    from utils.custom_exceptions import TikTokRecorderError
    from utils.dependencies import check_ffmpeg
    from check_updates import check_updates

    try:
        # validate and parse command line arguments
        args, mode = validate_and_parse_args()

        # check ffmpeg binary (supports custom path via -ffmpeg-path)
        check_ffmpeg(args.ffmpeg_path or "ffmpeg")

        # check for updates
        if args.update_check is True:
            logger.info("Checking for updates...\n")
            if check_updates():
                exit()
        else:
            logger.info("Skipped update check\n")

        # read cookies from the config file
        cookies = read_cookies()

        # run the recordings based on the parsed arguments
        if args.watchlist and args.watcher:
            run_watcher_supervised(args, mode, cookies)
        elif args.watchlist:
            run_supervised(args, mode, cookies)
        else:
            run_recordings(args, mode, cookies)

    except TikTokRecorderError as ex:
        logger.error(f"Application Error: {ex}")

    except Exception as ex:
        logger.critical(f"Generic Error: {ex}", exc_info=True)


if __name__ == "__main__":
    # print the banner
    from utils.utils import banner

    banner()

    # check and install dependencies
    from utils.dependencies import check_and_install_dependencies

    check_and_install_dependencies()

    # set up signal handling for graceful shutdown
    multiprocessing.freeze_support()

    # run
    main()
