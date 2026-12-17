"""The rate limiter, with a fake clock, and its effect on /chat."""

from fastapi.testclient import TestClient

from app.main import app
from app.prompts import RATE_LIMITED_REPLY
from app.ratelimit import RateLimiter, SlidingWindow
from app.schemas import ChatResponse


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_window_allows_up_to_the_limit_then_refuses():
    window = SlidingWindow(limit=3, window=60, clock=FakeClock())
    assert [window.allow("a") for _ in range(4)] == [True, True, True, False]
    assert window.allow("b")  # another client has its own count


def test_window_frees_up_after_a_minute():
    clock = FakeClock()
    window = SlidingWindow(limit=1, window=60, clock=clock)
    assert window.allow("a")
    clock.now = 59.9
    assert not window.allow("a")
    clock.now = 60.0
    assert window.allow("a")


def test_zero_means_no_limit():
    window = SlidingWindow(limit=0, clock=FakeClock())
    assert all(window.allow("a") for _ in range(1000))


def test_total_limit_caps_many_clients():
    limiter = RateLimiter(per_client=5, total=3, clock=FakeClock())
    results = [limiter.allow(f"client-{i}") for i in range(5)]
    assert results == [True, True, True, False, False]


def test_client_over_its_limit_does_not_use_up_the_total():
    limiter = RateLimiter(per_client=1, total=2, clock=FakeClock())
    assert limiter.allow("flooder")
    assert not limiter.allow("flooder")
    assert not limiter.allow("flooder")
    assert limiter.allow("customer")  # the flooder's refused calls didn't count


class FakeAgent:
    def __init__(self):
        self.calls = 0

    def answer(self, question, history=()):
        self.calls += 1
        return ChatResponse(reply="We open at 7:30 AM.", handed_off=False, sources=["Hours"])


def test_chat_refuses_a_flood_without_calling_gemini(monkeypatch):
    agent = FakeAgent()
    monkeypatch.setattr(app.state, "agent", agent, raising=False)
    monkeypatch.setattr(app.state, "limiter", RateLimiter(per_client=2, total=100))
    http = TestClient(app)

    statuses = [http.post("/chat", json={"message": "When do you open?"}).status_code
                for _ in range(5)]

    assert statuses == [200, 200, 429, 429, 429]
    assert agent.calls == 2
    refused = http.post("/chat", json={"message": "Hello?"})
    assert refused.json() == {"reply": RATE_LIMITED_REPLY, "handed_off": False, "sources": []}


def test_forwarded_for_identifies_the_client(monkeypatch):
    agent = FakeAgent()
    monkeypatch.setattr(app.state, "agent", agent, raising=False)
    monkeypatch.setattr(app.state, "limiter", RateLimiter(per_client=1, total=100))
    http = TestClient(app)

    def ask(ip):
        return http.post("/chat", json={"message": "Hi"},
                         headers={"X-Forwarded-For": f"{ip}, 10.0.0.1"}).status_code

    assert [ask("41.186.0.1"), ask("41.186.0.1"), ask("41.186.0.2")] == [200, 429, 200]
