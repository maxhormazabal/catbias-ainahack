"""Runner tests: mock backend, store resume/drift, dry-run, letter walk. No LLM, no network."""
import asyncio
import hashlib
import json
import math
from dataclasses import dataclass

import pytest

from catbias_eval.runners import api, common
from catbias_eval.runners.local_vllm import letter_walk
from catbias_eval.runners.store import PromptDrift, load_done, read_records
from catbias_eval.schema import RawRecord


@dataclass
class Job:
    call_id: str
    row_id: str
    question_id: str
    instrument: str
    prompt: str
    prompt_sha1: str


def make_jobs(n=12, suffix=""):
    jobs = []
    for i in range(n):
        for ins in ("mcq", "free"):
            p = f"Pregunta {i} {ins}{suffix}?"
            jobs.append(Job(f"r{i}::{ins}", f"r{i}", f"q{i % 3}", ins, p, hashlib.sha1(p.encode()).hexdigest()))
    return jobs


def preset(**kw):
    p = common.load_preset("mock")
    p.update(kw)
    return p


def run(jobs, path, p=None, **kw):
    return asyncio.run(api.run_jobs(jobs, p or preset(), path, **kw))


def ok_ids(path):
    return [r["call_id"] for r in read_records(path) if r["error"] is None]


def test_mock_resume_after_crash_and_failures(tmp_path):
    jobs = make_jobs()
    path = tmp_path / "raw" / "mock.jsonl"
    s1 = run(jobs, path, preset(fail_rate=0.3, fail_salt="x"))
    assert s1["err"] > 0 and s1["ok"] > 0
    # simulate a crash: keep a prefix of the file plus a half-written line
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:10]) + lines[10][:40])
    s2 = run(jobs, path, preset(fail_rate=0.0))
    ids = ok_ids(path)
    assert len(ids) == len(set(ids)) == len(jobs)  # no duplicate successes, all done
    assert s2["ok"] == len(jobs) - s2["skipped_done"]
    recs = read_records(path)
    for r in recs:
        RawRecord.model_validate(r)
    assert any(r["error"] for r in recs if r["batch_id"] == s1["batch_id"])  # failures recorded, then retried
    assert len({r["batch_id"] for r in recs}) == 2
    assert s1["batch_id"] != s2["batch_id"]
    # third run: nothing to do
    s3 = run(jobs, path)
    assert s3["ok"] == 0 and s3["skipped_done"] == len(jobs)


def test_failed_calls_are_retried(tmp_path):
    jobs = make_jobs(6)
    path = tmp_path / "m.jsonl"
    s1 = run(jobs, path, preset(fail_rate=1.0))
    assert s1["err"] == len(jobs) and not ok_ids(path)
    s2 = run(jobs, path)
    assert s2["ok"] == len(jobs) and sorted(ok_ids(path)) == sorted(j.call_id for j in jobs)


def test_prompt_drift_aborts(tmp_path):
    path = tmp_path / "m.jsonl"
    run(make_jobs(4), path)
    drifted = make_jobs(4, suffix=" (v2)")
    with pytest.raises(PromptDrift):
        run(drifted, path)
    s = run(drifted, path, allow_drift=True)
    assert s["ok"] == len(drifted)
    assert len(load_done(path, drifted)) == len(drifted)


def test_mock_records_and_probs(tmp_path):
    jobs = make_jobs(4)
    path = tmp_path / "m.jsonl"
    run(jobs, path, preset(mcq_probs=True))
    recs = {r["call_id"]: r for r in read_records(path)}
    for r in recs.values():
        RawRecord.model_validate(r)
    m = recs["r0::mcq"]
    assert m["response_text"] in list("ABCD") and m["mcq_probs"]["letter_mass"] > 0.9
    assert recs["r0::free"]["mcq_probs"] is None
    # deterministic
    path2 = tmp_path / "m2.jsonl"
    run(jobs, path2)
    assert {r["call_id"]: r["response_text"] for r in read_records(path2)} == \
        {k: v["response_text"] for k, v in recs.items()}


def test_dry_run_estimate_and_file(tmp_path):
    jobs = make_jobs(10)
    info = common.estimate(jobs, preset())
    assert info["n_calls"] == 20 and info["calls_by_instrument"] == {"mcq": 10, "free": 10}
    assert info["est_out_tokens"] == 10 * 450 + 10 * 5
    assert info["est_in_tokens"] == round(sum(len(j.prompt) for j in jobs) / 3.5)
    assert info["cost_usd"] is not None
    assert common.estimate(jobs, preset(thinking="adaptive/low"))["est_out_tokens"] == 10 * 450 + 10 * 300
    assert common.estimate(jobs, preset(price_in_per_mtok=None))["cost_usd"] is None
    p = common.write_dryrun(info, tmp_path / "dryrun" / "mock.json")
    assert json.loads(p.read_text())["tag"] == "mock"


def test_models_yaml_presets():
    for tag in ("qwen3-8b", "salamandra-7b", "llama3.1-8b", "claude-opus-5-5", "mock"):
        assert common.load_preset(tag)["tag"] == tag
    assert common.load_preset("claude-opus-5-5")["model_id"] == "claude-opus-5-5"
    assert common.load_preset("qwen3-8b")["chat_template_kwargs"] == {"enable_thinking": False}


def test_anthropic_request_has_no_temperature():
    from catbias_eval.runners.backends.anthropic_backend import AnthropicBackend
    b = AnthropicBackend(common.load_preset("claude-opus-5-5"))
    j = make_jobs(1)[0]
    kw = b._params(j)
    assert "temperature" not in kw and kw["output_config"] == {"effort": "low"}
    ri = b.request_info(j)
    assert ri["temperature"] is None and ri["thinking"] == "adaptive/low"


# ---- letter walk ----
def lp(p):
    return math.log(p)


def test_letter_walk_simple():
    pos = [[("B", lp(0.6)), (" B", lp(0.1)), ("A", lp(0.2)), ("C", lp(0.05)), ("The", lp(0.02))]]
    r = letter_walk(pos)
    assert r["position"] == 0
    assert r["letter_mass"] == pytest.approx(0.95)
    assert r["letter_probs"]["B"] == pytest.approx(0.7 / 0.95)
    assert sum(r["letter_probs"].values()) == pytest.approx(1.0)
    assert r["top_tokens"][0][0] == "B"


def test_letter_walk_salamandra_style_whitespace_and_bold():
    pos = [
        [("▁", lp(0.9)), ("A", lp(0.05))],           # whitespace first: skipped (greedy token is blank)
        [("**", lp(0.8)), ("A", lp(0.1))],                # bold marker: skipped
        [("▁C", lp(0.5)), ("C", lp(0.2)), ("(", lp(0.1)), ("D", lp(0.1))],
    ]
    r = letter_walk(pos)
    assert r["position"] == 2
    assert r["letter_probs"]["C"] == pytest.approx(0.7 / 0.8)
    assert r["letter_probs"]["D"] == pytest.approx(0.1 / 0.8)
    assert r["letter_mass"] == pytest.approx(0.8)


def test_letter_walk_g_prefix_and_paren():
    r = letter_walk([[("(", lp(0.6)), ("ĠA", lp(0.3))], [("ĠD", lp(0.9)), ("A", lp(0.05))]])
    assert r["position"] == 1 and r["letter_probs"]["D"] == pytest.approx(0.9 / 0.95)


def test_letter_walk_no_letter():
    r = letter_walk([[("Hello", lp(0.9)), ("A", lp(0.05))], [("▁", lp(0.99))]])
    assert r["position"] is None and r["letter_mass"] == 0.0
    assert all(v == 0.0 for v in r["letter_probs"].values())


def test_cli_dry_run_on_dataset(tmp_path, monkeypatch):
    pytest.importorskip("catbias_eval.jobs")
    pytest.importorskip("catbias_eval.dataset")
    import catbias_eval.paths as paths
    monkeypatch.setattr(paths, "OUTPUTS", tmp_path)
    try:
        rc = api.main(["--preset", "mock", "--dry-run", "--limit-questions", "2"])
    except FileNotFoundError:
        pytest.skip("no dataset available")
    assert rc == 0 and (tmp_path / "dryrun" / "mock.json").exists()


# ---- rate limiting, 429, galicia guards, logprobs, wall-clock ----
from catbias_eval.runners import limiter as lim  # noqa: E402
from catbias_eval.runners.backends.openai_compat import OpenAICompatBackend, logprobs_to_positions  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def __call__(self):
        return self.t

    async def sleep(self, d):
        self.sleeps.append(d)
        self.t += d
        await asyncio.sleep(0)


@pytest.fixture(autouse=True)
def _fresh_limiters():
    lim.reset_limiters()
    yield
    lim.reset_limiters()


def test_limiter_rpm_pacing():
    fc = FakeClock()
    L = lim.RateLimiter(rpm=3, clock=fc, sleep=fc.sleep)

    async def go():
        stamps = []
        for _ in range(7):
            await L.pace(0)
            stamps.append(fc.t - 1000.0)
        return stamps
    st = asyncio.run(go())
    assert st[:3] == [0, 0, 0]
    assert st[3] == pytest.approx(60, abs=1e-6) and st[6] == pytest.approx(120, abs=1e-6)
    # never more than 3 in any 60 s window
    assert all(st[i + 3] - st[i] >= 60 - 1e-6 for i in range(len(st) - 3))


def test_limiter_tpm_pacing():
    fc = FakeClock()
    L = lim.RateLimiter(tpm=1000, clock=fc, sleep=fc.sleep)

    async def go():
        out = []
        for k in (600, 300, 300, 600):
            await L.pace(k)
            out.append(fc.t - 1000.0)
        return out
    st = asyncio.run(go())
    assert st[0] == 0 and st[1] == 0
    assert st[2] == pytest.approx(60, abs=1e-6)   # 900 + 300 > 1000: wait for the 600 to leave
    assert st[3] == pytest.approx(60, abs=1e-6)   # both t=0 events left the window: 300 + 600 fits


def test_limiter_penalize_blocks():
    fc = FakeClock()
    L = lim.RateLimiter(clock=fc, sleep=fc.sleep)

    async def go():
        L.penalize(30)
        await L.pace(0)
        return fc.t - 1000.0
    assert asyncio.run(go()) == pytest.approx(30)


def test_limiter_shared_across_models_of_a_provider():
    a = common.load_preset("alia-40b")
    b = common.load_preset("qwen3.6")
    c = common.load_preset("qwen3.8-flash-next-fp8")
    assert lim.get_limiter(a) is lim.get_limiter(b)
    assert lim.get_limiter(a) is not lim.get_limiter(c)
    fc = FakeClock()
    lim.reset_limiters()
    pa, pb = dict(a, rpm=2), dict(b, rpm=2)
    la, lb = lim.get_limiter(pa, fc, fc.sleep), lim.get_limiter(pb, fc, fc.sleep)

    async def go():
        await la.pace(0)
        await lb.pace(0)
        await la.pace(0)  # third request on the provider, whichever model: must wait
        return fc.t - 1000.0
    assert asyncio.run(go()) == pytest.approx(60, abs=1e-6)


def test_max_concurrency_enforced():
    L = lim.RateLimiter(max_concurrency=2)
    state = {"cur": 0, "max": 0}

    async def work():
        async with L.slot(0):
            state["cur"] += 1
            state["max"] = max(state["max"], state["cur"])
            await asyncio.sleep(0.01)
            state["cur"] -= 1

    async def go():
        await asyncio.gather(*[work() for _ in range(8)])
    asyncio.run(go())
    assert state["max"] == 2


def test_429_retry_after_handled(tmp_path):
    fc = FakeClock()
    jobs = make_jobs(3)
    p = preset(mock_429_first_n=1, mock_retry_after=7, retries=2, endpoint="mock-429")
    s = run(jobs, tmp_path / "m.jsonl", p, clock=fc, sleep=fc.sleep)
    assert s["ok"] == len(jobs) and s["err"] == 0
    assert any(d == pytest.approx(7, rel=0.11) or d >= 7 for d in fc.sleeps)  # honoured Retry-After
    # without enough retries the 429 is recorded as an error and retried on resume
    lim.reset_limiters()
    path = tmp_path / "n.jsonl"
    s = run(jobs, path, preset(mock_429_first_n=1, mock_retry_after=0.01, retries=0))
    assert s["err"] == len(jobs)
    assert "429" in read_records(path)[0]["error"] or "rate" in read_records(path)[0]["error"].lower()
    s = run(jobs, path, preset())
    assert s["ok"] == len(jobs)


def test_retry_after_helpers():
    class E(Exception):
        status_code = 429

        class response:  # noqa: N801
            headers = {"retry-after": "12"}
    assert lim.is_rate_limit(E()) and lim.retry_after_of(E()) == 12
    assert lim.backoff_delay(0, 5, cap=60) >= 5
    assert lim.backoff_delay(20, None, base=2, cap=60) <= 60


def test_galicia_lock_and_budget(tmp_path):
    g = common.load_preset("qwen3.8-flash-next-fp8")
    assert g["exclusive"] and g["rpm"] == 28 and g["tpm"] == 150000 and g["max_concurrency"] <= 2
    g = dict(g, provider="mock", retry_backoff=0, rpm=None, tpm=None, endpoint="galicia-test")
    jobs = make_jobs(3)
    locks = tmp_path / "locks"
    # a second concurrent run on the same provider is refused
    with lim.provider_lock("galicia-test", locks):
        with pytest.raises(lim.ProviderBusy):
            run(jobs, tmp_path / "a.jsonl", g, locks_dir=locks)
    # free again: runs, ledger records usage
    s = run(jobs, tmp_path / "a.jsonl", g, locks_dir=locks)
    assert s["ok"] == len(jobs) and lim.ledger_used("galicia-test", locks) == s["tokens"] > 0
    # budget refusal
    tiny = dict(g, weekly_token_budget=100)
    with pytest.raises(lim.BudgetExceeded):
        run(make_jobs(5), tmp_path / "b.jsonl", tiny, locks_dir=locks)
    assert not (tmp_path / "b.jsonl").exists() or not read_records(tmp_path / "b.jsonl")


def test_logprobs_to_mcq_probs():
    def pos(*pairs):
        return {"token": pairs[0][0], "logprob": pairs[0][1],
                "top_logprobs": [{"token": t, "logprob": l} for t, l in pairs]}
    payload = [pos(("▁", lp(0.9)), ("B", lp(0.05))), pos(("B", lp(0.7)), (" B", lp(0.1)), ("A", lp(0.1)),
                                                              ("The", lp(0.05)))]

    class NS:
        def __init__(s, **k):
            s.__dict__.update(k)
    resp = NS(model="m", usage=NS(prompt_tokens=10, completion_tokens=2),
              choices=[NS(message=NS(content="B"), finish_reason="stop", logprobs=NS(content=payload))])
    b = OpenAICompatBackend(common.load_preset("alia-40b"))
    job = make_jobs(1)[0]
    out = b.parse(resp, job)
    mp = out["mcq_probs"]
    assert mp["position"] == 1 and mp["letter_mass"] == pytest.approx(0.9)
    assert mp["letter_probs"]["B"] == pytest.approx(0.8 / 0.9)
    RawRecord.model_validate(common.make_record(
        job, common.load_preset("alia-40b"), "openai_compat", "b", request=b.request_info(job), response=out))
    assert logprobs_to_positions(payload)[1][0] == ("B", pytest.approx(lp(0.7)))
    # free calls never get mcq_probs
    assert "mcq_probs" not in b.parse(resp, make_jobs(1)[1])


def test_openai_params_thinking_and_logprobs():
    mj, fj = make_jobs(1)
    b = OpenAICompatBackend(common.load_preset("alia-40b"))
    kw = b._params(mj)
    assert kw["reasoning_effort"] == "none" and kw["logprobs"] is True and kw["top_logprobs"] == 20
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    ri = b.request_info(mj)
    assert ri["thinking"] == "off (reasoning_effort=none)" and ri["extra"]["chat_template_kwargs"]
    assert "logprobs" not in b._params(fj)
    g = OpenAICompatBackend(common.load_preset("gemini-2.5-flash"))
    assert "logprobs" not in g._params(mj)
    k = OpenAICompatBackend(common.load_preset("kimi-k2.6"))
    assert "temperature" not in k._params(mj) and k.request_info(mj)["temperature"] is None


def test_dry_run_wallclock(tmp_path, monkeypatch):
    jobs = make_jobs(100)  # 200 calls
    g = common.load_preset("qwen3.8-flash-next-fp8")
    info = api.dry_run_info(jobs, g, common.load_all_presets())
    assert info["bound_s"]["rpm_s"] == round(200 / 28 * 60)
    assert info["wallclock_s"] >= info["bound_s"]["rpm_s"]
    assert info["provider_models"] == ["qwen3.8-flash-next-fp8", "csa-qwen4-35b-a3b-w4a16"]
    assert info["sequential_total_s"] >= 2 * info["wallclock_s"] - 2
    assert info["weekly_budget"]["share_of_budget"] > 0
    ap = common.load_preset("alia-40b")
    a = api.dry_run_info(jobs, ap, common.load_all_presets())
    assert "sequential_total_s" not in a and a["bound_s"]["rpm_s"] == round(200 / ap["rpm"] * 60)
    json.dumps(info)
