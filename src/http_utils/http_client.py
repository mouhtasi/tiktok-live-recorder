from http.client import HTTPException

import requests

from utils.enums import StatusCode
from utils.logger_manager import logger
from utils.utils import is_termux


def network_errors() -> tuple:
    """The base classes of every network fault an HttpClient can raise.

    curl_cffi's derive from OSError, not from requests' RequestException, so a
    catch of the latter alone misses them, and a catch of OSError also takes a
    full disk. A function, not a constant: Debian never loads curl_cffi here,
    and an `except` only evaluates this once there is a fault.
    """
    errors = (requests.RequestException, HTTPException, ConnectionError, TimeoutError)
    if is_termux():
        return errors
    from curl_cffi.requests.exceptions import RequestException as CurlRequestException

    return (*errors, CurlRequestException)


class _TimedSession(requests.Session):
    """A requests session with a default (connect, read) timeout.

    🚨 Plain requests has NO default timeout: a silent server holds the call
    forever. Until 2026-12-23 is_termux() was True on Debian, so this was the
    session every monitor used on tiktak's prod. On 2026-12-11 tikrec.com went
    silent, calls hung up to 334 s, and §94's guard ended 99 monitors as stuck.
    A caller's own `timeout=` still wins (the live stream sets its own).
    """

    def __init__(self, timeout):
        super().__init__()
        self.default_timeout = timeout

    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", self.default_timeout)
        return super().request(method, url, **kwargs)


class HttpClient:
    # (connect, read) for every request that sets none. TikTok's endpoints
    # answered in ≤ 5.6 s at p99.9 over 7 days (tiktak prod, to 2026-12-11),
    # so a 20 s read cuts almost nothing. Connect stays 10 s: Linux resends a
    # lost SYN at 1, 3 and 7 s, and the connect phase was never measured. A
    # poll makes up to 1 tikrec + 9 TikTok + 2 page calls (the owner-session
    # retry repeats the chain): 15 + 9 × 30 + 2 × 50 = 385 s, inside three
    # quarters of the 600 s stuck budget (POLL_BUDGET_S).
    # tests/test_http_timeouts.py holds these claims.
    # 🚨 Known gaps (review, 2026-12-11), left to §94's stuck guard: on the
    # requests path the read limit is per socket read, so a server that sends
    # a byte every few seconds is never cut; and urllib3 spends the connect
    # limit once per resolved address. Neither is the 12-11 failure, and
    # neither holds every monitor at once the way a silent tikrec did.
    DEFAULT_TIMEOUT = (10, 20)

    def __init__(self, proxy=None, cookies=None):
        self.req = None
        self.req_stream = requests

        self.proxy = proxy
        self.cookies = cookies
        self.headers = {
            "Sec-Ch-Ua": '"Not/A)Brand";v="8", "Chromium";v="126"',
            "Sec-Ch-Ua-Mobile": "?0",
            "Sec-Ch-Ua-Platform": '"Windows"',
            "Accept-Language": "en-US",
            "Upgrade-Insecure-Requests": "1",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.6478.127 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,application/json,text/plain,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-User": "?1",
            "Sec-Fetch-Dest": "document",
            "Priority": "u=0, i",
            "Referer": "https://www.tiktok.com/",
            "Origin": "https://www.tiktok.com",
        }

        self.configure_session()

    def configure_session(self) -> None:
        self.req_stream = _TimedSession(self.DEFAULT_TIMEOUT)

        if is_termux():
            self.req = self.req_stream
        else:
            from curl_cffi import Session, CurlSslVersion, CurlOpt

            self.req = Session(
                impersonate="chrome136",
                http_version="v1",
                curl_options={CurlOpt.SSLVERSION: CurlSslVersion.TLSv1_2},
                timeout=self.DEFAULT_TIMEOUT,
            )

        self.req.headers.update(self.headers)
        self.req_stream.headers.update(self.headers)

        # Cookies go out only with a login session. Without one there is
        # nothing to gain, and cookies.json's `tt-target-idc` alone got the
        # lookups refused (tiktak prod, 2026-12-23: 1 of 4 against 4 of 4).
        cookies = self.cookies or {}
        if cookies.get("sessionid") or cookies.get("sessionid_ss"):
            self.req.cookies.update(cookies)
            self.req_stream.cookies.update(cookies)

        self.check_proxy()

    def check_proxy(self) -> None:
        if self.proxy is None:
            return

        logger.info(f"Testing {self.proxy}...")
        proxies = {"http": self.proxy, "https": self.proxy}

        response = requests.get("https://ifconfig.me/ip", proxies=proxies, timeout=10)

        if response.status_code == StatusCode.OK:
            self.req.proxies.update(proxies)
            logger.info("Proxy set up successfully")
