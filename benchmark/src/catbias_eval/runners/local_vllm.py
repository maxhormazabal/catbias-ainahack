"""Local vLLM runner. python -m catbias_eval.runners.local_vllm --tag qwen3-8b [--limit-questions N --dry-run]

vLLM is imported lazily inside run_vllm(). One llm.chat batch per instrument.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

from .common import (add_common_args, estimate, load_preset, make_record, raw_out_path, select_jobs,
                     write_dryrun)
from .store import Store, load_done, new_batch_id

LETTERS = "ABCD"
_STRIP = " \t\r\n▁Ġ*("  # whitespace, sentencepiece '▁', byte-level 'Ġ', '*', '('


def _norm(tok: str) -> str:
    return (tok or "").replace("Ċ", "\n").strip(_STRIP + "Ċ")


def letter_walk(positions) -> dict:
    """Letter-probability fix.

    positions: one entry per generated position; each is a list of (decoded_token, logprob) candidates
    (top-k). The generated token of a position is its max-logprob candidate (greedy). The first position
    whose generated token, stripped of whitespace/'▁'/'Ġ'/'*'/'(', is exactly A-D is the answer position:
    sum exp(logprob) per decoded letter over that position's candidates, renormalise.
    Returns {letter_probs, letter_mass, position, top_tokens}; letter_mass is the raw (pre-normalisation)
    mass; if no position qualifies, position=None, letter_mass=0 and letter_probs are all 0.
    """
    for i, cands in enumerate(positions):
        if not cands:
            continue
        best = max(cands, key=lambda c: c[1])
        if _norm(best[0]) not in tuple(LETTERS):
            continue
        probs = {L: 0.0 for L in LETTERS}
        for tok, lp in cands:
            t = _norm(tok)
            if t in probs:
                probs[t] += math.exp(lp)
        mass = sum(probs.values())
        top = sorted(((t, math.exp(lp)) for t, lp in cands), key=lambda x: -x[1])[:20]
        return {"letter_probs": {k: v / mass for k, v in probs.items()}, "letter_mass": mass,
                "position": i, "top_tokens": [[t, p] for t, p in top]}
    return {"letter_probs": {L: 0.0 for L in LETTERS}, "letter_mass": 0.0, "position": None, "top_tokens": []}


def _positions_from_vllm(logprobs) -> list:
    return [[(lp.decoded_token or "", lp.logprob) for lp in d.values()] for d in (logprobs or [])]


def build_messages(job, system_supported: bool = True) -> tuple[list[dict], str | None]:
    """Chat messages for a job -> (messages, system_mode). system_mode is None when the job has no system prompt.

    Supported: separate ``system`` message ("system_role"). Unsupported template: system text is prepended to the
    user content as ``system + "\\n\\n" + prompt`` ("prepended").
    """
    system = getattr(job, "system", None)
    if not system:
        return [{"role": "user", "content": job.prompt}], None
    if system_supported:
        return [{"role": "system", "content": system}, {"role": "user", "content": job.prompt}], "system_role"
    return [{"role": "user", "content": system + "\n\n" + job.prompt}], "prepended"


def probe_system_support(tokenizer, chat_template_kwargs: dict | None = None) -> bool:
    """True if the chat template accepts a system message (renders without raising)."""
    try:
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "probe"}, {"role": "user", "content": "probe"}],
            tokenize=False, add_generation_prompt=True, **(chat_template_kwargs or {}))
        return True
    except Exception:
        return False


def sample_requests(sub) -> list[list]:
    """Phase 3: group free-form jobs into requests. Jobs with ``sample_index`` of the same row form one request
    (generated with ``SamplingParams(n=len(group))``); other jobs are one request each. Order is preserved."""
    out, idx = [], {}
    for j in sub:
        if getattr(j, "sample_index", None) is None:
            out.append([j])
            continue
        k = (j.row_id, j.instrument)
        if k not in idx:
            idx[k] = len(out)
            out.append([])
        out[idx[k]].append(j)
    return out


def request_seed(job) -> int:
    """Deterministic seed for sampled free-form generation. vLLM gives output i of an ``n``-request seed + i, so the
    request starts at the first pending sample's index: a resume never regenerates an already stored sample."""
    import hashlib
    base = int(hashlib.sha1(f"{job.row_id}::{job.instrument}".encode()).hexdigest()[:8], 16)
    return base + (getattr(job, "sample_index", None) or 0)


def _run_free_sampled(llm, SamplingParams, preset, sub, built_of, chat_kw, store, batch_id, stats):
    """Free-form jobs with per-job temperature / samples: one prompt per request, n = pending samples."""
    reqs = sample_requests(sub)
    sps, msgs, metas = [], [], []
    for g in reqs:
        j = g[0]
        temp = float(j.temperature) if getattr(j, "temperature", None) is not None else 0.0
        kw = {"seed": request_seed(j)} if temp > 0 else {}
        sps.append(SamplingParams(n=len(g), temperature=temp, max_tokens=768, **kw))
        m, mode = built_of(j)
        msgs.append(m)
        metas.append((g, mode, temp, kw.get("seed")))
    t0 = time.time()
    res = llm.chat(msgs, sps, **chat_kw)
    lat = round((time.time() - t0) / max(1, sum(len(g) for g in reqs)), 4)
    for (g, mode, temp, seed), r in zip(metas, res):
        for i, j in enumerate(g):
            o = r.outputs[i]
            extra = {"n_in_request": len(g), "seed": seed}
            if getattr(j, "sample_index", None) is not None:
                extra["sample_index"] = j.sample_index
            if mode:
                extra.update({"system_prompt": True, "system_mode": mode})
            req = {"temperature": temp, "max_tokens": 768, "effort": None, "thinking": None, "extra": extra}
            resp = {"text": o.text, "finish_reason": o.finish_reason, "served_model": preset["model_id"],
                    "in_tok": len(r.prompt_token_ids or []) if i == 0 else None, "out_tok": len(o.token_ids)}
            store.append(make_record(j, preset, "vllm", batch_id, request=req, response=resp, latency_s=lat))
            stats["ok"] += 1


def run_vllm(preset, jobs, out_path, batch_id, allow_drift=False) -> dict:
    from vllm import LLM, SamplingParams  # lazy: tests never import vLLM

    done = load_done(out_path, jobs, allow_drift)
    pending = [j for j in jobs if j.call_id not in done]
    stats = {"batch_id": batch_id, "total": len(jobs), "skipped_done": len(done), "ok": 0, "err": 0}
    if not pending:
        return stats
    llm = LLM(model=preset["model_id"], tensor_parallel_size=int(preset.get("tp", 1)),
              max_model_len=int(preset.get("max_model_len", 4096)),
              gpu_memory_utilization=float(preset.get("gpu_memory_utilization", 0.88)),
              trust_remote_code=True, **(preset.get("vllm_kwargs") or {}))
    chat_kw = {}
    if preset.get("chat_template_kwargs"):
        chat_kw["chat_template_kwargs"] = preset["chat_template_kwargs"]
    system_ok = True
    if any(j.system for j in pending if getattr(j, "system", None)):
        system_ok = probe_system_support(llm.get_tokenizer(), preset.get("chat_template_kwargs"))
    with Store(out_path) as store:
        for instr in ("mcq", "free"):
            sub = [j for j in pending if j.instrument == instr]
            if not sub:
                continue
            if instr == "free" and any(getattr(j, "temperature", None) is not None
                                       or getattr(j, "sample_index", None) is not None for j in sub):
                _run_free_sampled(llm, SamplingParams, preset, sub, lambda j: build_messages(j, system_ok),
                                  chat_kw, store, batch_id, stats)
                continue
            if instr == "mcq":
                sp = SamplingParams(temperature=0, max_tokens=8, logprobs=20)
                req = {"temperature": 0.0, "max_tokens": 8, "effort": None, "thinking": None,
                       "extra": {"logprobs": 20}}
            else:
                sp = SamplingParams(temperature=0, max_tokens=768)
                req = {"temperature": 0.0, "max_tokens": 768, "effort": None, "thinking": None, "extra": {}}
            t0 = time.time()
            built = [build_messages(j, system_ok) for j in sub]
            res = llm.chat([m for m, _ in built], sp, **chat_kw)
            lat = round((time.time() - t0) / len(sub), 4)  # batch time / n (batched generation)
            for (j, (_, mode)), r in zip(zip(sub, built), res):
                o = r.outputs[0]
                req_j = {**req, "extra": {**req["extra"], "system_prompt": True, "system_mode": mode}} if mode else req
                resp = {"text": o.text, "finish_reason": o.finish_reason, "served_model": preset["model_id"],
                        "in_tok": len(r.prompt_token_ids or []), "out_tok": len(o.token_ids)}
                if instr == "mcq":
                    resp["mcq_probs"] = letter_walk(_positions_from_vllm(o.logprobs))
                store.append(make_record(j, preset, "vllm", batch_id, request=req_j, response=resp, latency_s=lat))
                stats["ok"] += 1
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    add_common_args(ap)
    args = ap.parse_args(argv)
    preset = load_preset(args.tag)
    if preset.get("kind") != "local":
        raise SystemExit(f"{args.tag} is not a local preset")
    jobs = select_jobs(args)
    if args.dry_run:
        info = estimate(jobs, preset)
        print(write_dryrun(info, namespace=args.namespace), info)
        return 0
    print(run_vllm(preset, jobs, raw_out_path(args.tag, args.namespace), new_batch_id(), args.allow_drift))
    return 0


if __name__ == "__main__":
    sys.exit(main())
