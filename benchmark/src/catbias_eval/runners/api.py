"""API runner (async). python -m catbias_eval.runners.api --preset claude-opus-5-5 [--dry-run --batch ...]"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
import time

from . import limiter as lim
from .common import (add_common_args, estimate, load_all_presets, load_preset, make_record, raw_out_path,
                     select_jobs, wallclock, write_dryrun)
from .store import Store, load_done, new_batch_id


def make_backend(preset: dict):
    kind = preset["provider"]
    if kind == "anthropic":
        from .backends.anthropic_backend import AnthropicBackend
        return AnthropicBackend(preset)
    if kind == "openai_compat":
        from .backends.openai_compat import OpenAICompatBackend
        return OpenAICompatBackend(preset)
    if kind in ("mock", "sim"):
        from .backends.mock import MockBackend
        return MockBackend(preset)
    raise SystemExit(f"unknown provider {kind!r}")


async def _one(job, backend, preset, batch_id, store, sem, stats, limiter, sleep):
    retries = int(preset.get("retries", 2))
    base = float(preset.get("retry_backoff", 2.0))
    cap = float(preset.get("retry_cap", 60.0))
    req = backend.request_info(job)
    toks = lim.est_call_tokens(job, req.get("max_tokens") or 0)
    async with sem:
        t0 = time.time()
        err, resp = None, None
        for attempt in range(retries + 1):
            try:
                async with limiter.slot(toks):
                    resp = await backend.call(job)
                err = None
                break
            except Exception as e:  # recorded; retried on resume
                err = f"{type(e).__name__}: {e}"[:500]
                if attempt >= retries:
                    break
                if lim.is_rate_limit(e):
                    # shared across the provider: nothing is released before the delay has passed
                    limiter.penalize(lim.backoff_delay(attempt, lim.retry_after_of(e), max(base, 1.0), cap))
                elif base > 0:
                    await sleep(lim.backoff_delay(attempt, None, base, cap))
        rec = make_record(job, preset, backend.provider, batch_id, request=req,
                          response=resp, error=err, latency_s=round(time.time() - t0, 3))
        store.append(rec)
        if err:
            stats["err"] += 1
        else:
            stats["ok"] += 1
            stats["tokens"] += (resp.get("in_tok") or 0) + (resp.get("out_tok") or 0)


def sample_groups(jobs) -> tuple[list[list], list]:
    """Split jobs into n-sampling groups (>= 2 pending samples of the same row x instrument) and single jobs."""
    by: dict[tuple, list] = {}
    singles = []
    for j in jobs:
        if getattr(j, "sample_index", None) is None:
            singles.append(j)
        else:
            by.setdefault((j.row_id, j.instrument), []).append(j)
    groups = []
    for g in by.values():
        if len(g) >= 2:
            groups.append(sorted(g, key=lambda j: j.sample_index))
        else:
            singles.extend(g)
    return groups, singles


def _n_rejected(e: Exception) -> bool:
    """True when the provider refused the request itself (HTTP 400/404/422 or no status at all, e.g. a TypeError);
    429, 5xx, timeouts and connection errors are transient and retried."""
    if lim.is_rate_limit(e):
        return False
    code = getattr(e, "status_code", None)
    if code is not None:
        return 400 <= int(code) < 500 and int(code) != 408
    return not any(t in type(e).__name__ for t in ("Timeout", "Connection"))


async def _group(jobs, backend, preset, batch_id, store, sem, stats, limiter, sleep, state):
    """Phase 3: all samples of one prompt in one request with ``n``; automatic fallback to separate calls.

    - Request rejected, or no choice has content: n-sampling is disabled for the rest of the run (the flag is read
      after the semaphore, so queued groups see it) and the samples are requested one by one.
    - Fewer non-empty choices than requested: only the missing samples are requested one by one.
    - Transient errors are retried up to ``retries`` times, then this prompt falls back to separate calls.
    """
    missing = list(jobs)
    retries = int(preset.get("retries", 2))
    base = float(preset.get("retry_backoff", 2.0))
    cap = float(preset.get("retry_cap", 60.0))
    n = len(jobs)
    async with sem:
        if state["n_ok"]:
            toks = lim.est_call_tokens(jobs[0], (backend.request_info(jobs[0]).get("max_tokens") or 0) * n)
            resps = None
            t0 = time.time()
            for attempt in range(retries + 1):
                try:
                    async with limiter.slot(toks):
                        stats["n_requests"] = stats.get("n_requests", 0) + 1
                        resps = await backend.call_n(jobs[0], n)
                    break
                except Exception as e:
                    if _n_rejected(e):
                        state["n_ok"] = False
                        stats["n_disabled"] = f"{type(e).__name__}: {e}"[:300]
                        break
                    if attempt >= retries or not state["n_ok"]:
                        break
                    if lim.is_rate_limit(e):
                        limiter.penalize(lim.backoff_delay(attempt, lim.retry_after_of(e), max(base, 1.0), cap))
                    elif base > 0:
                        await sleep(lim.backoff_delay(attempt, None, base, cap))
            lat = round(time.time() - t0, 3)
            if resps is not None:
                good = [r for r in resps if (r.get("text") or "").strip()][:n]
                if not good:
                    state["n_ok"] = False
                    stats["n_disabled"] = "n-request returned no non-empty choice"
                for i, (j, r) in enumerate(zip(jobs, good)):
                    if i == 0 and resps:  # usage covers the whole request: keep it on the first record only
                        r = {**r, "in_tok": resps[0].get("in_tok"), "out_tok": resps[0].get("out_tok")}
                    req = backend.request_info(j)
                    req = {**req, "extra": {**(req.get("extra") or {}), "n_in_request": n}}
                    store.append(make_record(j, preset, backend.provider, batch_id, request=req, response=r,
                                             latency_s=lat))
                    stats["ok"] += 1
                    stats["tokens"] += (r.get("in_tok") or 0) + (r.get("out_tok") or 0)
                missing = jobs[len(good):]
    if missing:
        stats["n_fallback_calls"] = stats.get("n_fallback_calls", 0) + len(missing)
        await asyncio.gather(*[_one(j, backend, preset, batch_id, store, sem, stats, limiter, sleep) for j in missing])


async def run_jobs(jobs, preset, out_path, *, concurrency=None, allow_drift=False, batch=False,
                   locks_dir=None, clock=None, sleep=None) -> dict:
    """Run pending jobs of `jobs` for `preset`, appending to out_path. Returns stats.

    Exclusive providers (preset `exclusive: true`) hold a file lock for the whole run; providers with a
    `weekly_token_budget` refuse to start if the estimate would exceed it and record usage in a ledger.
    """
    done = load_done(out_path, jobs, allow_drift)
    pending = [j for j in jobs if j.call_id not in done]
    batch_id = new_batch_id()
    stats = {"batch_id": batch_id, "total": len(jobs), "skipped_done": len(done), "ok": 0, "err": 0, "tokens": 0}
    if not pending:
        return stats
    ep = preset.get("endpoint") or preset["tag"]
    with contextlib.ExitStack() as stack:
        if preset.get("exclusive"):
            stack.enter_context(lim.provider_lock(ep, locks_dir))
        if preset.get("weekly_token_budget"):
            e = estimate(pending, preset)
            lim.check_budget(ep, e["est_in_tokens"] + e["est_out_tokens"], preset["weekly_token_budget"], locks_dir)
        try:
            await _run_pending(pending, preset, out_path, batch_id, stats, concurrency, batch, clock, sleep)
        finally:
            if preset.get("weekly_token_budget") and stats["tokens"]:
                lim.ledger_add(ep, stats["tokens"], locks_dir)
    return stats


async def _run_pending(pending, preset, out_path, batch_id, stats, concurrency, batch, clock, sleep):
    backend = make_backend(preset)
    limiter = lim.get_limiter(preset, clock, sleep)
    sleep = sleep or asyncio.sleep
    with Store(out_path) as store:
        if batch:
            if not hasattr(backend, "call_batch"):
                raise SystemExit("--batch is only supported for the anthropic provider")
            res = await backend.call_batch(pending)
            for j in pending:
                r = res.get(j.call_id)
                err = None if isinstance(r, dict) else (f"{r}" if r else "missing from batch results")
                store.append(make_record(j, preset, backend.provider, batch_id, request=backend.request_info(j),
                                         response=r if isinstance(r, dict) else None, error=err))
                stats["err" if err else "ok"] += 1
        else:
            n = int(concurrency or preset.get("concurrency") or preset.get("max_concurrency") or 8)
            sem = asyncio.Semaphore(n)
            groups, singles = sample_groups(pending) if getattr(backend, "supports_n", False) else ([], pending)
            state = {"n_ok": True}
            await asyncio.gather(*[_one(j, backend, preset, batch_id, store, sem, stats, limiter, sleep)
                                   for j in singles],
                                 *[_group(g, backend, preset, batch_id, store, sem, stats, limiter, sleep, state)
                                   for g in groups])


def dry_run_info(jobs, preset, all_presets=None) -> dict:
    """Calls / tokens / cost + wall-clock; for exclusive providers also sequential total and budget share."""
    backend = make_backend(preset)
    mt = lambda j: backend.request_info(j).get("max_tokens") or 0  # noqa: E731
    info = estimate(jobs, preset)
    info.update(wallclock(jobs, preset, mt))
    if any(getattr(j, "sample_index", None) is not None for j in jobs):  # phase 3: one request with n vs separate
        groups, singles = sample_groups(jobs)
        reqs = singles + [g[0] for g in groups]
        info["request_modes"] = {
            "n_sampling_enabled": bool(preset.get("n_sampling")),
            "n_in_one_request": {"n_requests": len(reqs), **wallclock(reqs, preset, mt)},
            "separate_requests": {"n_requests": len(jobs), **wallclock(jobs, preset, mt)}}
    info["limits"] = {k: preset.get(k) for k in ("rpm", "tpm", "max_concurrency", "concurrency")}
    ep = preset.get("endpoint")
    if preset.get("exclusive") and ep and all_presets:
        tot_s, models = 0, []
        for t, p in all_presets.items():
            if p.get("endpoint") == ep:
                b = make_backend(p)
                w = wallclock(jobs, p, lambda j, b=b: b.request_info(j).get("max_tokens") or 0)["wallclock_s"]
                tot_s += w
                models.append(t)
        info["provider_models"] = models
        info["sequential_total_s"] = tot_s
        info["sequential_total_h"] = round(tot_s / 3600, 2)
    budget = preset.get("weekly_token_budget")
    if budget:
        used = lim.ledger_used(ep)
        this = info["est_in_tokens"] + info["est_out_tokens"]
        info["weekly_budget"] = {"budget": budget, "ledger_used": used, "this_run": this,
                                 "share_of_budget": round(this / budget, 4),
                                 "ok": used + this <= budget}
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--batch", action="store_true", help="Anthropic Message Batches (50%% cost)")
    add_common_args(ap)
    args = ap.parse_args(argv)
    preset = load_preset(args.preset)
    if preset.get("kind") == "local":
        raise SystemExit("local preset: use catbias_eval.runners.local_vllm")
    jobs = select_jobs(args)
    if args.dry_run:
        info = dry_run_info(jobs, preset, load_all_presets())
        print(write_dryrun(info, namespace=args.namespace), info)
        return 0
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    try:
        stats = asyncio.run(run_jobs(jobs, preset, raw_out_path(args.preset, args.namespace), concurrency=args.concurrency,
                                     allow_drift=args.allow_drift, batch=args.batch))
    except (lim.ProviderBusy, lim.BudgetExceeded) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(stats)
    return 1 if stats["err"] else 0


if __name__ == "__main__":
    sys.exit(main())
