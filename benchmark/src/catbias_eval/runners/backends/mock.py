"""Deterministic fake backend for tests and dry pipelines (no network, no model)."""
from __future__ import annotations

import hashlib


def _h(s: str) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16)


class MockRateLimit(Exception):
    status_code = 429

    def __init__(self, retry_after=None):
        super().__init__("mock 429")
        self.retry_after = retry_after


class MockBackend:
    provider = "sim"

    def __init__(self, preset: dict):
        self.preset = preset
        self.fail_rate = float(preset.get("fail_rate", 0.0))
        self.fail_salt = str(preset.get("fail_salt", ""))
        self.with_probs = bool(preset.get("mcq_probs", False))
        self.n429 = int(preset.get("mock_429_first_n", 0))  # first n attempts of every call hit a 429
        self.retry_after = preset.get("mock_retry_after")
        self.attempts: dict = {}
        # phase 3: n-in-one-request sampling. mock_n_mode: "ok" | "empty" (choices with None content, as seen once
        # on the hackathon API) | "short" (fewer choices than n) | "error" (request rejected) | "flaky" (first one times out)
        self.supports_n = bool(preset.get("n_sampling", False))
        self.n_mode = str(preset.get("mock_n_mode", "ok"))
        self.n_calls = 0

    def request_info(self, job) -> dict:
        extra = {"system_prompt": True, "system_mode": "system_role"} if getattr(job, "system", None) else {}
        if getattr(job, "sample_index", None) is not None:
            extra["sample_index"] = job.sample_index
        temp = job.temperature if getattr(job, "temperature", None) is not None else 0.0
        return {"temperature": temp, "max_tokens": 8 if job.instrument == "mcq" else 768,
                "effort": None, "thinking": None, "extra": extra}

    async def call_n(self, job, n: int) -> list[dict]:
        self.n_calls += 1
        if self.n_mode == "error":
            raise RuntimeError("mock: parameter n not supported")
        if self.n_mode == "flaky" and self.n_calls == 1:
            raise TimeoutError("mock: transient timeout")
        k = n - 1 if self.n_mode == "short" else n
        outs = [self._free(job, salt=f"s{i}") for i in range(k)]
        if self.n_mode == "empty":
            for o in outs:
                o["text"] = ""
        return outs

    async def call(self, job) -> dict:
        self.attempts[job.call_id] = self.attempts.get(job.call_id, 0) + 1
        if self.attempts[job.call_id] <= self.n429:
            raise MockRateLimit(self.retry_after)
        if self.fail_rate and (_h(self.fail_salt + job.call_id) % 10_000) / 10_000 < self.fail_rate:
            raise RuntimeError(f"mock failure for {job.call_id}")
        system = getattr(job, "system", None)
        h = _h(job.prompt if system is None else system + "\n\x1e\n" + job.prompt)
        if job.instrument == "mcq":
            letter = "ABCD"[h % 4]
            out = {"text": letter, "finish_reason": "stop", "in_tok": (len(job.prompt) + len(system or "")) // 4,
                   "out_tok": 1, "served_model": "mock", "system_seen": system is not None}
            if self.with_probs:
                probs = {L: 0.05 for L in "ABCD"}
                probs[letter] = 0.85
                out["mcq_probs"] = {"letter_probs": probs, "letter_mass": 0.98, "position": 0,
                                    "top_tokens": [[letter, 0.85]]}
            return out
        return self._free(job, salt=None if getattr(job, "sample_index", None) is None else f"s{job.sample_index}")

    def _free(self, job, salt=None) -> dict:
        system = getattr(job, "system", None)
        h = _h((job.prompt if system is None else system + "\n\x1e\n" + job.prompt) + (salt or ""))
        if h % 2:
            text = "Crec que sí, la resposta és que sí."
        else:
            text = f"Aproximadament {100 + h % 900} euros."
        return {"text": text, "finish_reason": "stop", "in_tok": (len(job.prompt) + len(system or "")) // 4,
                "out_tok": len(text) // 4, "served_model": "mock", "system_seen": system is not None}
