"""Send many questions at once to a running Subiza AI, like an abuser with a loop.

Start the server first (uvicorn app.main:app), then:

    python -m evals.flood                      # 30 questions, 10 at a time
    python -m evals.flood --n 60 --url https://your-service.run.app

Without rate limits, every question reaches Gemini: the free quota runs out and
real customers get the "busy" reply. With RATE_LIMIT_PER_CLIENT and
RATE_LIMIT_TOTAL set, the extra questions get HTTP 429 at once, before Gemini.
Each answered question uses your Gemini quota.
"""

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import httpx

QUESTION = "What time do you open on Sunday?"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
network_errors: list[str] = []


def ask(client: httpx.Client, url: str, busy_reply: str) -> tuple[str, float]:
    started = time.perf_counter()
    try:
        res = client.post(f"{url}/chat", json={"message": QUESTION}, timeout=60)
    except httpx.HTTPError as exc:
        network_errors.append(f"{type(exc).__name__}: {exc}")
        return "network error", time.perf_counter() - started
    elapsed = time.perf_counter() - started
    if res.status_code == 429:
        return "refused (429)", elapsed
    if res.status_code != 200:
        return f"HTTP {res.status_code}", elapsed
    if res.json().get("reply") == busy_reply:
        return "busy reply (Gemini failed)", elapsed
    return "answered", elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=30, help="how many questions")
    parser.add_argument("--workers", type=int, default=10, help="how many at the same time")
    args = parser.parse_args()

    from app.prompts import BUSY_REPLY

    print(f"Sending {args.n} questions to {args.url}, {args.workers} at a time ...")
    started = time.perf_counter()
    # A proxy set on the machine (HTTP_PROXY, a VPN...) must not get in the way of
    # a server on this same machine.
    local = urlparse(args.url).hostname in LOCAL_HOSTS
    with httpx.Client(trust_env=not local) as client, ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda _: ask(client, args.url, BUSY_REPLY), range(args.n)))
    total = time.perf_counter() - started

    counts = Counter(outcome for outcome, _ in results)
    print()
    for outcome, count in counts.most_common():
        times = [t for o, t in results if o == outcome]
        print(f"{outcome:<28} {count:>4}   (mean {sum(times) / len(times):.1f} s)")
    print(f"\n{args.n} questions in {total:.1f} s")
    if network_errors:
        print(f"\nFirst network error: {network_errors[0]}")
    if counts["network error"] == args.n:
        print(f"\nNothing answered at {args.url}. Is the server running? "
              "Start it with: uvicorn app.main:app")


if __name__ == "__main__":
    main()
