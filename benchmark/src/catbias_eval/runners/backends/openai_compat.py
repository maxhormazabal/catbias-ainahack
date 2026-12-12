"""OpenAI-compatible chat backend (OpenAI, Gemini, Kimi, Z.AI, BSC ainahack, Cluster Galicia).

Preset fields: model_id, base_url, api_key_env (name only), max_tokens_key, sampling (dict or null),
mcq_max_tokens, free_max_tokens, extra_body, reasoning_effort ("none" turns thinking off on open models),
chat_template_kwargs (fallback thinking switch, sent in extra_body), logprobs (bool, default true),
top_logprobs (default 20), n_sampling (bool, provider-level: free-form samples requested as one call with ``n``;
the runner falls back to separate calls automatically).
Phase 3: ``job.temperature`` (when set) overrides the preset sampling temperature for that job.
"""
from __future__ import annotations

import os


def logprobs_to_positions(content) -> list:
    """OpenAI-style choices[0].logprobs.content -> [[(token, logprob), ...], ...] for letter_walk."""
    out = []
    for item in content or []:
        g = item if isinstance(item, dict) else item.model_dump()
        tops = g.get("top_logprobs") or []
        cands = [(t["token"], t["logprob"]) for t in tops]
        if not cands and g.get("token") is not None:
            cands = [(g["token"], g["logprob"])]
        out.append(cands)
    return out


class OpenAICompatBackend:
    provider = "openai_compat"

    def __init__(self, preset: dict):
        self.preset = preset
        self._client = None

    def _get(self):
        if self._client is None:
            from openai import AsyncOpenAI
            key = os.environ.get(self.preset["api_key_env"])
            if not key:
                raise RuntimeError(f"env var {self.preset['api_key_env']} not set")
            # max_retries=0: retries / 429 pacing are handled by the runner's shared limiter
            self._client = AsyncOpenAI(base_url=self.preset.get("base_url"), api_key=key, max_retries=0)
        return self._client

    def _max_tokens(self, job) -> int:
        if job.instrument == "mcq":
            return int(self.preset.get("mcq_max_tokens", 16))
        return int(self.preset.get("free_max_tokens", 1024))

    def _want_logprobs(self, job) -> bool:
        return job.instrument == "mcq" and bool(self.preset.get("logprobs", True))

    def _extra_body(self) -> dict:
        eb = dict(self.preset.get("extra_body") or {})
        if self.preset.get("chat_template_kwargs"):
            eb["chat_template_kwargs"] = self.preset["chat_template_kwargs"]
        return eb

    def _thinking_label(self):
        if self.preset.get("thinking"):
            return self.preset["thinking"]
        if self.preset.get("reasoning_effort"):
            return f"off (reasoning_effort={self.preset['reasoning_effort']})"
        if self.preset.get("chat_template_kwargs"):
            return "off (chat_template_kwargs)"
        return None

    def _params(self, job) -> dict:
        msgs = [{"role": "user", "content": job.prompt}]
        if getattr(job, "system", None):
            msgs.insert(0, {"role": "system", "content": job.system})
        kw = dict(model=self.preset["model_id"], messages=msgs)
        kw[self.preset.get("max_tokens_key", "max_tokens")] = self._max_tokens(job)
        kw.update(self.preset.get("sampling") or {})
        if getattr(job, "temperature", None) is not None:
            kw["temperature"] = job.temperature
        if self.preset.get("reasoning_effort"):
            kw["reasoning_effort"] = self.preset["reasoning_effort"]
        if self._want_logprobs(job):
            kw["logprobs"] = True
            kw["top_logprobs"] = int(self.preset.get("top_logprobs", 20))
        eb = self._extra_body()
        if eb:
            kw["extra_body"] = eb
        return kw

    def request_info(self, job) -> dict:
        samp = self.preset.get("sampling") or {}
        extra = self._extra_body()
        if self._want_logprobs(job):
            extra["top_logprobs"] = int(self.preset.get("top_logprobs", 20))
        if getattr(job, "system", None):
            extra.update({"system_prompt": True, "system_mode": "system_role"})
        temp = samp.get("temperature")
        if getattr(job, "temperature", None) is not None:
            temp = job.temperature
        if getattr(job, "sample_index", None) is not None:
            extra["sample_index"] = job.sample_index
        return {"temperature": temp, "max_tokens": self._max_tokens(job), "effort":
                self.preset.get("reasoning_effort"), "thinking": self._thinking_label(), "extra": extra}

    async def call(self, job) -> dict:
        r = await self._get().chat.completions.create(**self._params(job))
        return self.parse(r, job)

    @property
    def supports_n(self) -> bool:
        return bool(self.preset.get("n_sampling", False))

    async def call_n(self, job, n: int) -> list[dict]:
        """One request with ``n`` choices; one parsed response per returned choice (usage on the first only)."""
        r = await self._get().chat.completions.create(**self._params(job), n=n)
        out = []
        for i, ch in enumerate(r.choices or []):
            d = self.parse(r, job, ch)
            if i:
                d["in_tok"] = d["out_tok"] = None
            out.append(d)
        return out

    def parse(self, r, job, ch=None) -> dict:
        ch = ch if ch is not None else r.choices[0]
        u = r.usage
        out = {"text": (ch.message.content if ch.message is not None else None) or "", "finish_reason": ch.finish_reason, "served_model": r.model,
               "in_tok": getattr(u, "prompt_tokens", None), "out_tok": getattr(u, "completion_tokens", None)}
        lp = getattr(ch, "logprobs", None)
        if job.instrument == "mcq" and lp is not None and getattr(lp, "content", None):
            from ..local_vllm import letter_walk
            out["mcq_probs"] = letter_walk(logprobs_to_positions(lp.content))
        return out
