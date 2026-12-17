"""Caps how many questions reach Gemini, to protect real customers and the bill.

Every question costs two Gemini calls (one embedding, one answer), and /chat is
open to anyone. Without a cap, one person with a loop can use up the quota and
leave every real customer with the "busy" reply.

Two limits, both per minute and per server instance:
- per client: one person cannot crowd out the others;
- in total: the ceiling on what this instance can spend, whatever the clients.

The client is identified by IP address. On Cloud Run that comes from the
X-Forwarded-For header, which a client can also set, so the per-client limit
can be dodged; the total limit cannot. Set a limit to 0 to switch it off.
"""

import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request

WINDOW_SECONDS = 60.0
MAX_TRACKED_CLIENTS = 10_000  # forget idle clients beyond this, to bound memory


class SlidingWindow:
    """Allows at most `limit` hits per key in any `window`-second span."""

    def __init__(
        self,
        limit: int,
        window: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.limit = limit
        self.window = window
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = self.clock()
        with self._lock:
            if len(self._hits) > MAX_TRACKED_CLIENTS:
                self._forget_idle(now)
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True

    def _forget_idle(self, now: float) -> None:
        for key in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window]:
            del self._hits[key]


class RateLimiter:
    """The per-client limit, then the total limit."""

    def __init__(
        self,
        per_client: int,
        total: int,
        window: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.per_client = SlidingWindow(per_client, window, clock)
        self.total = SlidingWindow(total, window, clock)

    def allow(self, client: str) -> bool:
        # A client over its own limit doesn't use up the total.
        return self.per_client.allow(client) and self.total.allow("all")


def client_id(request: Request) -> str:
    """The caller's IP: the first X-Forwarded-For entry behind a proxy, else the socket."""
    forwarded = request.headers.get("X-Forwarded-For", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first
    return request.client.host if request.client else "unknown"
