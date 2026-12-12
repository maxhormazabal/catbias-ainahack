"""Per-provider rate limiting, 429 handling helpers, exclusive-provider lock and weekly token ledger.

One limiter per (base_url, api_key_env), shared by all models of that endpoint within a process.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import random
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


class RateLimiter:
    """Sliding 60 s window on requests (rpm) and estimated tokens (tpm) + max in-flight requests."""

    def __init__(self, rpm=None, tpm=None, max_concurrency=None, clock=time.monotonic, sleep=asyncio.sleep):
        self.rpm, self.tpm = rpm, tpm
        self.max_concurrency = int(max_concurrency) if max_concurrency else None
        self.clock, self.sleep = clock, sleep
        self._events: deque = deque()  # (t, tokens)
        self._blocked_until = 0.0
        self._lock = None
        self._sem = None
        self._loop = None

    def _init_async(self):
        loop = asyncio.get_running_loop()
        if self._lock is None or self._loop is not loop:  # new event loop (e.g. a second asyncio.run)
            self._loop = loop
            self._lock = asyncio.Lock()
            self._sem = asyncio.Semaphore(self.max_concurrency) if self.max_concurrency else None

    def penalize(self, seconds: float) -> None:
        """A 429 was seen: no request is released by this limiter before now + seconds."""
        self._blocked_until = max(self._blocked_until, self.clock() + seconds)

    def _wait_needed(self, now: float, tokens: float) -> float:
        while self._events and self._events[0][0] <= now - 60:
            self._events.popleft()
        wait = max(0.0, self._blocked_until - now)
        if self.rpm and len(self._events) >= self.rpm:
            wait = max(wait, self._events[0][0] + 60 - now)
        if self.tpm:
            drop = sum(k for _, k in self._events) + tokens - self.tpm
            if drop > 0:
                cum = 0.0
                for t, k in self._events:
                    cum += k
                    if cum >= drop:
                        wait = max(wait, t + 60 - now)
                        break
        return wait

    async def pace(self, tokens: float = 0) -> None:
        self._init_async()
        if self.tpm:
            tokens = min(tokens, self.tpm)  # a single oversize call must still be releasable
        async with self._lock:
            while True:
                now = self.clock()
                wait = self._wait_needed(now, tokens)
                if wait <= 0:
                    break
                await self.sleep(wait)
            self._events.append((self.clock(), tokens))

    @contextlib.asynccontextmanager
    async def slot(self, tokens: float = 0):
        self._init_async()
        if self._sem:
            await self._sem.acquire()
        try:
            await self.pace(tokens)
            yield
        finally:
            if self._sem:
                self._sem.release()


_LIMITERS: dict = {}


def reset_limiters() -> None:
    _LIMITERS.clear()


def get_limiter(preset: dict, clock=None, sleep=None) -> RateLimiter:
    """Shared limiter for the preset's endpoint (keyed by base_url + key env var, not by model)."""
    key = (preset.get("base_url"), preset.get("api_key_env"), preset.get("endpoint"))
    if key not in _LIMITERS:
        kw = {}
        if clock:
            kw["clock"] = clock
        if sleep:
            kw["sleep"] = sleep
        _LIMITERS[key] = RateLimiter(preset.get("rpm"), preset.get("tpm"), preset.get("max_concurrency"), **kw)
    return _LIMITERS[key]


def est_call_tokens(job, max_tokens: int) -> float:
    return (len(job.prompt) + len(getattr(job, "system", None) or "")) / 3.5 + (max_tokens or 0)


# ---- 429 / retry helpers ----
def is_rate_limit(e: Exception) -> bool:
    return getattr(e, "status_code", None) == 429


def retry_after_of(e: Exception):
    v = getattr(e, "retry_after", None)
    if v is None:
        headers = getattr(getattr(e, "response", None), "headers", None)
        if headers is not None:
            v = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def backoff_delay(attempt: int, retry_after=None, base: float = 2.0, cap: float = 60.0, rng=random) -> float:
    """Retry-After if given (plus up to 10 % jitter), else exponential backoff with full-ish jitter, capped."""
    if retry_after is not None:
        return min(cap, retry_after * (1 + 0.1 * rng.random()))
    return min(cap, base * 2 ** attempt) * (0.5 + 0.5 * rng.random())


# ---- exclusive provider lock + weekly ledger ----
class ProviderBusy(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def locks_dir() -> Path:
    from catbias_eval.paths import OUTPUTS
    return Path(OUTPUTS) / "locks"


@contextlib.contextmanager
def provider_lock(name: str, directory=None):
    """Exclusive flock on <locks>/<name>.lock for the whole run (released on exit or process death)."""
    import fcntl
    d = Path(directory) if directory else locks_dir()
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / f"{name}.lock", "w")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ProviderBusy(f"another run holds the {name} lock; runs on {name} must be sequential")
        yield
    finally:
        f.close()


def _week_key() -> str:
    y, w, _ = datetime.now(timezone.utc).isocalendar()
    return f"{y}-W{w:02d}"


def ledger_used(name: str, directory=None) -> int:
    p = (Path(directory) if directory else locks_dir()) / f"{name}_usage.json"
    if not p.exists():
        return 0
    d = json.loads(p.read_text())
    return int(d.get("tokens", 0)) if d.get("week") == _week_key() else 0


def ledger_add(name: str, tokens: int, directory=None) -> int:
    d = Path(directory) if directory else locks_dir()
    d.mkdir(parents=True, exist_ok=True)
    total = ledger_used(name, d) + int(tokens)
    (d / f"{name}_usage.json").write_text(json.dumps({"week": _week_key(), "tokens": total}))
    return total


def check_budget(name: str, est_tokens: int, budget, directory=None) -> None:
    if budget is None:
        return
    used = ledger_used(name, directory)
    if used + est_tokens > budget:
        raise BudgetExceeded(f"{name}: weekly budget {budget} tokens; used {used} + estimate {est_tokens} exceeds it")
