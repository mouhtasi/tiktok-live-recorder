"""
Every monitor request has a time limit, and a slow tikrec falls back fast.

## The failure (tiktak prod, 2026-12-11)

tikrec.com stopped answering 04:25–04:42. Prod runs Debian, which has no
``ID_LIKE``, so ``is_termux()`` is True there and the monitors use a plain
``requests`` session — which has no default timeout. tikrec calls hung for up
to 334 s. A poll past its 600 s promise is "stuck" (§94), so the supervisor
ended 99 monitors. When tikrec came back, the hung calls returned together and
every monitor fell back to the WAF-prone direct endpoint in the same minute:
86 WAF blocks in 04:40, about 2 a minute normally.

The 7-day ``request_log`` also showed TikTok's own endpoints silent for up to
456 s, so the limit belongs on the session, not on the tikrec call alone. Seven
call sites in ``tiktok_api.py`` go straight to ``http_client.get``; a default in
``_get`` would have missed them.

## Why the tests use a real socket

A mocked ``Timeout`` proves only that the handler catches it. These tests point
both real sessions (``requests`` and ``curl_cffi``) at a local server that
accepts and never answers. Each call runs in a thread with a join limit, so the
old code fails the test instead of hanging the suite.
"""

import threading
import time
from unittest.mock import Mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import http_utils.http_client as http_client_mod
from core.tiktok_api import TikTokAPI
from core.tiktok_recorder import TikTokRecorder
from http_utils.http_client import HttpClient

# Small enough that a working limit ends each test in about a second.
FAST = (1, 0.5)
# A hung call must end inside this, or the limit did not fire.
JOIN_S = 6


@pytest.fixture
def server():
    """Local HTTP server: /hang never answers; /api-live/... answers a roomId."""
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/hang") or self.path.startswith("/tiktok/room/api/sign"):
                release.wait(30)
                return
            body = b'{"data": {"user": {"roomId": "7400000000000000001"}}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    release.set()
    httpd.shutdown()
    httpd.server_close()


def _run(fn):
    """Run fn in a thread; return (finished, result-or-exception, seconds)."""
    out = {}

    def target():
        start = time.monotonic()
        try:
            out["value"] = fn()
        except Exception as e:  # the timeout itself is the expected outcome
            out["value"] = e
        out["s"] = time.monotonic() - start

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(JOIN_S)
    return (not t.is_alive()), out.get("value"), out.get("s")


def _client(monkeypatch, *, termux):
    monkeypatch.setattr(http_client_mod, "is_termux", lambda: termux)
    return HttpClient(proxy=None, cookies=None)


@pytest.mark.parametrize(
    "termux, attr",
    [(True, "req"), (False, "req"), (False, "req_stream")],
    ids=["requests-session (Debian prod)", "curl_cffi-session", "stream-session"],
)
def test_session_default_ends_a_silent_server(monkeypatch, server, termux, attr):
    monkeypatch.setattr(HttpClient, "DEFAULT_TIMEOUT", FAST, raising=False)
    session = getattr(_client(monkeypatch, termux=termux), attr)

    finished, value, _ = _run(lambda: session.get(f"{server}/hang"))

    assert finished, f"{attr} (termux={termux}) has no time limit: still waiting after {JOIN_S} s"
    assert isinstance(value, Exception), f"a silent server answered: {value!r}"


def test_explicit_timeout_wins_over_the_default(monkeypatch, server):
    monkeypatch.setattr(HttpClient, "DEFAULT_TIMEOUT", (60, 60), raising=False)
    session = _client(monkeypatch, termux=True).req

    finished, value, _ = _run(lambda: session.get(f"{server}/hang", timeout=FAST))

    assert finished and isinstance(value, Exception)


@pytest.mark.parametrize("termux", [True, False], ids=["requests", "curl_cffi"])
def test_silent_tikrec_falls_back_to_the_direct_endpoint(monkeypatch, server, termux):
    """The session default is set long, so only tikrec's own limit can end it."""
    monkeypatch.setattr(HttpClient, "DEFAULT_TIMEOUT", (60, 60), raising=False)
    monkeypatch.setattr(TikTokAPI, "TIKREC_TIMEOUT", FAST, raising=False)
    api = TikTokAPI.__new__(TikTokAPI)
    api.BASE_URL = server
    api.API_URL = f"{server}/api-live/user/room/"
    api.TIKREC_API = server
    api._events_file = None
    api._user = "tester"
    api.http_client = _client(monkeypatch, termux=termux).req

    finished, value, seconds = _run(lambda: api.get_room_id_from_user("someone"))

    assert finished, f"a silent tikrec held the poll past {JOIN_S} s"
    assert value == "7400000000000000001", f"no fallback answer: {value!r}"
    assert seconds < 4


def test_worst_case_poll_fits_well_inside_the_stuck_budget():
    """One poll can make 1 tikrec call, 9 TikTok API calls and 2 live-page
    fetches: the signed fetch, the direct fallback, room/info, check_alive,
    then get_live_url's room/info and page scrape — and the owner-session retry
    repeats the TikTok part. Each term takes its full limit. The first version
    counted 3 calls (review round 1). A quarter of the budget stays free for a
    second resolved address and the supervisor's 5 s pass."""
    worst = (
        sum(TikTokAPI.TIKREC_TIMEOUT)
        + 9 * sum(HttpClient.DEFAULT_TIMEOUT)
        + 2 * sum(TikTokAPI.PAGE_TIMEOUT)
    )
    assert worst < 0.75 * TikTokRecorder.POLL_BUDGET_S, worst


def test_the_limits_do_not_cut_normal_answers():
    """Measured on prod, 7 days to 2026-12-11: TikTok's endpoints p99.9 ≤ 5.6 s,
    tikrec p99 43.5 s. TikTok's read limit stays above 5.6 s × 3; tikrec's is
    short on purpose (a slow tikrec costs a fallback, not a lost poll).
    Connect was cut to 5 s in round 1 with no measurement (review round 2):
    Linux resends a lost SYN at 1, 3 and 7 s, so 5 s allows only two."""
    assert HttpClient.DEFAULT_TIMEOUT[0] >= 10
    assert HttpClient.DEFAULT_TIMEOUT[1] >= 17
    assert TikTokAPI.TIKREC_TIMEOUT[1] >= 5


def test_live_page_fetch_has_its_own_longer_limit():
    """The page scrape downloads a whole HTML page. On curl_cffi a (connect,
    read) pair is ONE limit on the whole call (TIMEOUT_MS = connect + read), so
    the session default would cut a slow page at 30 s; before this branch
    curl_cffi's own default was 30 s total. The page is not in request_log, so
    no measurement backs a shorter one (review round 2). A cut page is
    swallowed into None and the poll reads LIVE_RESTRICTION: a missed live."""
    api = TikTokAPI.__new__(TikTokAPI)
    api.BASE_URL = "https://www.tiktok.com"
    api.http_client = Mock()
    api.http_client.get.return_value = Mock(text="")

    api._get_stream_url_from_page("someone")

    assert api.http_client.get.call_args.kwargs.get("timeout") == TikTokAPI.PAGE_TIMEOUT
    assert sum(TikTokAPI.PAGE_TIMEOUT) >= 45
