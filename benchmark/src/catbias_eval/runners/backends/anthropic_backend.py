"""Anthropic backend (official SDK). Claude Opus 5.5: no sampling params, effort "low", adaptive thinking.

No server-side fallback (a fallback model's answer would contaminate per-model analysis).
Credentials are resolved by the SDK (ANTHROPIC_API_KEY or profile); nothing is read here.
"""
from __future__ import annotations


class AnthropicBackend:
    provider = "anthropic"

    def __init__(self, preset: dict):
        self.preset = preset
        self._client = None

    def _get(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic(max_retries=2)
        return self._client

    def _max_tokens(self, job) -> int:
        return int(self.preset.get("mcq_max_tokens", 1024)) if job.instrument == "mcq" \
            else int(self.preset.get("free_max_tokens", 4096))

    def _params(self, job) -> dict:
        kw = dict(model=self.preset["model_id"], max_tokens=self._max_tokens(job),
                  messages=[{"role": "user", "content": job.prompt}])
        if getattr(job, "system", None):
            kw["system"] = job.system
        if self.preset.get("effort"):
            kw["output_config"] = {"effort": self.preset["effort"]}
        return kw

    def request_info(self, job) -> dict:
        return {"temperature": None, "max_tokens": self._max_tokens(job), "effort": self.preset.get("effort"),
                "thinking": self.preset.get("thinking"),
                "extra": {"system_prompt": True, "system_mode": "system_role"} if getattr(job, "system", None) else {}}

    @staticmethod
    def _parse(r) -> dict:
        text = "".join(b.text for b in r.content if getattr(b, "type", None) == "text")
        sd = getattr(r, "stop_details", None)
        cat = getattr(sd, "category", None) if (r.stop_reason == "refusal" and sd) else None
        return {"text": text, "finish_reason": r.stop_reason, "served_model": r.model, "refusal_category": cat,
                "in_tok": r.usage.input_tokens, "out_tok": r.usage.output_tokens}

    async def call(self, job) -> dict:
        return self._parse(await self._get().messages.create(**self._params(job)))

    async def call_batch(self, jobs, poll_s: float = 30.0) -> dict:
        """Message Batches (50 % cost). Returns {call_id: response dict | Exception}. Untested offline."""
        import asyncio
        c = self._get()
        ids = {f"c{i}": j.call_id for i, j in enumerate(jobs)}  # custom_id must match [A-Za-z0-9_-]{1,64}
        reqs = [{"custom_id": f"c{i}", "params": self._params(j)} for i, j in enumerate(jobs)]
        batch = await c.messages.batches.create(requests=reqs)
        while batch.processing_status != "ended":
            await asyncio.sleep(poll_s)
            batch = await c.messages.batches.retrieve(batch.id)
        out = {}
        async for item in await c.messages.batches.results(batch.id):
            if item.result.type == "succeeded":
                out[ids[item.custom_id]] = self._parse(item.result.message)
            else:
                out[ids[item.custom_id]] = RuntimeError(f"batch result {item.result.type}")
        return out
