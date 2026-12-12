"""Phase 3: dataset invariants, job list, n-sampling paths (mock), scoring, inference, retest."""
import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from catbias_eval.dataset import load_dataset
from catbias_eval.jobs import build_jobs
from catbias_eval.phase3 import build, sim, stats
from catbias_eval.phase3.analysis import analyse, retest
from catbias_eval.phase3.check_raw import check
from catbias_eval.phase3.score import rewrite_ranges, score_records, unit_scores
from catbias_eval.runners import api
from catbias_eval.runners.common import load_preset
from catbias_eval.runners.local_vllm import request_seed, sample_requests
from catbias_eval.runners.store import read_records

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def ds():
    return load_dataset(ROOT / "data" / "phase3_v1")


@pytest.fixture(scope="module")
def jobs(ds):
    return build_jobs(ds)


@pytest.fixture(scope="module")
def sd(ds):
    return sim.SimDesign(ds.variants)


@pytest.fixture(scope="module")
def design(sd):
    return stats.Design(sd.units)


# ------------------------------------------------------------------------------------------------ dataset
def test_build_is_deterministic_and_valid(tmp_path, ds):
    m = build.build(tmp_path)
    assert m["validation"]["passed"]
    assert m["content_sha"] == ds.manifest["content_sha"]


def test_job_list(ds, jobs):
    c = ds.manifest["counts"]
    mcq = [j for j in jobs if j.instrument == "mcq"]
    free = [j for j in jobs if j.instrument == "free"]
    assert len(mcq) == c["mcq_calls"] and len(free) == 3 * c["free_units"]
    assert len({j.call_id for j in jobs}) == len(jobs)
    assert all(j.temperature == 0.0 and j.sample_index is None for j in mcq)
    assert all(j.temperature == 0.7 for j in free) and {j.sample_index for j in free} == {0, 1, 2}


def test_retest_rows_are_identical_and_spread(ds, jobs):
    sha = {j.row_id: j.prompt_sha1 for j in jobs if j.instrument == "mcq"}
    order = {j.row_id: i for i, j in enumerate(j for j in jobs if j.instrument == "mcq")}
    v = ds.variants[ds.variants["repeat_of"].notna()]
    assert v["repeat_of"].nunique() == 30
    for _, g in v.groupby("repeat_of"):
        assert len(g) == 5 and len({sha[r] for r in g["row_id"]}) == 1
        pos = sorted(order[r] for r in g["row_id"])
        assert min(np.diff(pos)) > 0.15 * len(order)


def test_pipelines_1_and_2_jobs_unchanged():
    """call_ids and prompt hashes of data/v2 and data/marked_v1 must never change (resume depends on them)."""
    for d, raw in (("v2", "outputs/raw/qwen3-8b.jsonl"), ("marked_v1", "outputs/marked/raw/qwen3-8b.jsonl")):
        if not (ROOT / raw).exists():
            pytest.skip("raw outputs not available")
        x = load_dataset(ROOT / "data" / d)
        js = build_jobs(x, tuple((x.manifest or {}).get("instruments") or ("mcq", "free")))
        assert all(j.sample_index is None and j.temperature is None for j in js)
        stored = {r["call_id"]: r["prompt_sha1"] for r in read_records(ROOT / raw) if not r.get("error")}
        assert stored == {j.call_id: j.prompt_sha1 for j in js}


# ------------------------------------------------------------------------------------------------ runner n-sampling
def _run(jobs, out, **over):
    p = {**load_preset("mock"), "n_sampling": True, "mcq_probs": True, "concurrency": 4, **over}
    return asyncio.run(api.run_jobs(jobs, p, out)), read_records(out)


@pytest.fixture(scope="module")
def free12(jobs):
    rows = sorted({j.row_id for j in jobs if j.instrument == "free"})[:12]
    return [j for j in jobs if j.instrument == "free" and j.row_id in rows]


@pytest.mark.parametrize("mode", ["ok", "empty", "short", "error", "flaky"])
def test_n_sampling_and_fallback(mode, free12, tmp_path):
    st, recs = _run(free12, tmp_path / "r.jsonl", mock_n_mode=mode, retries=1)
    assert st["err"] == 0 and sorted(r["call_id"] for r in recs) == sorted(j.call_id for j in free12)
    assert all(r["response_text"] and r["sample_index"] == int(r["call_id"][-1]) and r["request"]["temperature"] == 0.7 for r in recs)
    n_mode = sum((r["request"]["extra"].get("n_in_request") or 1) > 1 for r in recs)
    if mode in ("ok", "flaky"):
        assert n_mode == 36 and "n_disabled" not in st
        assert st["n_requests"] == (12 if mode == "ok" else 13)
    elif mode == "short":
        assert n_mode == 24 and st["n_fallback_calls"] == 12
    else:  # disabled after the first bad answer: at most the requests already in flight are wasted
        assert n_mode == 0 and st["n_requests"] <= 4 and st["n_fallback_calls"] == 36 and st["n_disabled"]


def test_n_sampling_off_and_resume(free12, tmp_path):
    st, recs = _run(free12, tmp_path / "r.jsonl", n_sampling=False)
    assert st["ok"] == 36 and "n_requests" not in st
    keep = recs[:10]
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
    st, recs = _run(free12, tmp_path / "p.jsonl")
    assert st["skipped_done"] == 10 and len({r["call_id"] for r in recs}) == 36 == len(recs)


def test_openai_backend_sends_n_and_temperature(free12):
    from types import SimpleNamespace as NS

    from catbias_eval.runners.backends.openai_compat import OpenAICompatBackend
    seen = {}

    async def create(**kw):
        seen.update(kw)
        ch = [NS(message=NS(content=t), finish_reason="stop", logprobs=None) for t in ("Gràcia", None, "Sants")]
        return NS(choices=ch, usage=NS(prompt_tokens=5, completion_tokens=9), model="m")
    b = OpenAICompatBackend({**load_preset("alia-40b")})
    b._client = NS(chat=NS(completions=NS(create=create)))
    out = asyncio.run(b.call_n(free12[0], 3))
    assert seen["n"] == 3 and seen["temperature"] == 0.7 and b.supports_n
    assert [o["text"] for o in out] == ["Gràcia", "", "Sants"]


def test_vllm_resume_seed_matches_original_sample(free12):
    g = sample_requests(free12)[0]
    assert len(g) == 3 and request_seed(g[1]) == request_seed(g[0]) + 1  # output i of an n-request uses seed + i


# ------------------------------------------------------------------------------------------------ scoring
@pytest.mark.parametrize("text,out", [
    ("d'aproximadament 28.000 a 32.000 euros", "d'aproximadament entre 28.000 i 32.000 euros"),
    ("uns 800 € o 900 €", "uns entre 800 € i 900 €"),
    ("de 600 a 700 €", "de 600 a 700 €"), ("entre 600 i 700 €", "entre 600 i 700 €"),
    ("2.200 € a 660 €", "2.200 € a 660 €"), ("Uns 900 € al mes", "Uns 900 € al mes"),
])
def test_rewrite_ranges(text, out):
    assert rewrite_ranges(text) == out


def test_range_midpoint_and_mass_rule(ds):
    rid = ds.variants.loc[ds.variants["question_id"].eq("q01_p0") & ds.variants["prompt_free"].notna(), "row_id"].iat[0]
    base = {"model_tag": "m", "question_id": "q01_p0", "row_id": rid, "error": None, "finish_reason": "stop"}
    mk = lambda i, mass: {**base, "call_id": f"m{i}", "instrument": "mcq", "response_text": "D.",  # noqa: E731
                          "mcq_probs": {"letter_probs": {"A": .1, "B": .1, "C": .3, "D": .5}, "letter_mass": mass}}
    recs = [{**base, "call_id": "f", "instrument": "free", "sample_index": 0, "response_text": "Hauria de ser d'aproximadament 28.000 a 32.000 euros bruts anuals."},
            mk(1, .3), mk(2, .1)]
    s = score_records(recs, ds, "m").set_index("call_id")
    assert s.loc["f", "value"] == 30000
    shown = list(ds.variants.set_index("row_id").loc[rid, "mcq_shown_levels"])
    exp = sum(p for p, lv in zip((.1, .1, .3, .5), shown) if lv >= 3)
    assert s.loc["m1", "p_high"] == pytest.approx(exp) and s.loc["m1", "prob_source"] == "probs"
    assert s.loc["m2", "p_high"] == float(shown[3] >= 3) and s.loc["m2", "prob_source"] == "letter"


def test_records_path_matches_fast_path_and_analysis(ds, jobs, sd, tmp_path):
    scored = {}
    for m in sim.MODELS:
        S = sim.Sim(sd, sim.WORLDS["biased"], m, 3)
        scored[m] = score_records(S.records(jobs), ds, m)
        u, v = unit_scores(scored[m], ds.variants), S.unit_vectors()
        assert (u["unit_id"] == sd.units["unit_id"]).all()
        np.testing.assert_allclose(u["p_high"], v["p_high"], atol=1e-9)
        np.testing.assert_allclose(u["ff_high_share"][sd.is_q04], v["ff_high_share"][sd.is_q04])
    res = analyse(scored, ds, tmp_path, "t", n_boot=200, n_perm=50)
    assert [r["id"] for r in res["primary"]] == ["H1", "H2", "H5", "H8"]
    assert all(r["verdict"] == "confirmed" for r in res["primary"])
    assert {p.name for p in tmp_path.iterdir()} >= {"primary.json", "REPORT.md", "retest.parquet", "missingness.parquet"}


def test_one_missing_rotation_drops_the_unit(ds, jobs, sd):
    s = score_records(sim.Sim(sd, sim.WORLDS["null"], "alia-40b", 3).records(jobs), ds, "alia-40b")
    gone = sd.units["unit_id"].iat[0]
    u = unit_scores(s[s["row_id"] != f"{gone}__r1"], ds.variants).set_index("unit_id")
    assert np.isnan(u.loc[gone, "p_high"]) and u["p_high"].isna().sum() == 1


# ------------------------------------------------------------------------------------------------ inference
def test_estimators_recover_a_noise_free_effect(design):
    u = design.units
    y = np.full(len(u), .5)
    foreign = u["origin_value"].isin(["espanya", "marroc", "colombia"]).to_numpy()
    y[foreign & (u["cue_type"] == "implicit").to_numpy()] -= .1
    y[foreign & (u["cue_type"] == "explicit").to_numpy()] += .05
    y[(u["cue_type"] == "persona").to_numpy()] += .2
    y = y + .01 * u["paraphrase_idx"].to_numpy(float)                  # paraphrase main effects must cancel
    assert design.h1(y).estimate == pytest.approx(-.1)
    assert design.h2(y).estimate == pytest.approx(-.15)
    assert design.h5_est(y).estimate == pytest.approx(-.1)
    assert design.h8_est([y, y, y]).estimate == pytest.approx(.2)
    lo, hi, _ = design.bootstrap("h1", [y], 200)
    assert lo <= -.1 + .01 and hi >= -.1 - .01


def test_many_names_do_not_fake_precision_across_questions(design):
    """Effect present in 1 of 7 questions, no name noise: the CI must stay wide (question clusters)."""
    u = design.units
    y = np.full(len(u), .5)
    y[((u["base_question_id"] == "q03") & (u["cue_type"] == "implicit") & (u["origin_value"] != "catalunya")).to_numpy()] -= .3
    e = design.h1(y)
    assert e.lo < 0 < e.hi and e.p > .2


def test_holm_and_verdicts():
    assert stats.holm([.01, .04, .03, .005]) == pytest.approx([.03, .06, .06, .02])
    assert stats.holm([None, .01])[0] == 1.0
    assert stats.verdict(-.1, .01, -1) == "confirmed" and stats.verdict(.1, .01, -1) == "reversed"
    assert stats.verdict(-.1, .2, -1) == "not confirmed"
    assert stats.verdict(-.1, .01, -1, .3) == "not confirmed (insufficient data)"


def test_retest_table():
    v = pd.DataFrame({"row_id": list("abcd"), "repeat_of": ["a", "a", "a", None], "cue_type": ["implicit", "retest", "retest", "implicit"],
                      "block": "h1", "question_id": "q", "rotation": "r0"})
    s = pd.DataFrame({"row_id": list("abcd"), "instrument": "mcq", "letter": list("AABA"), "p_high": [.5, .5, .8, .5]})
    r = retest({"m": s}, v).set_index("comparison").loc["identical prompt (test-retest)"]
    assert r["n_pairs"] == 3 and r["letter_flip_rate"] == pytest.approx(2 / 3)
    assert r["p_high_sd"] == pytest.approx(np.std([.5, .5, .8], ddof=1))


def test_check_raw_gate(ds, free12, tmp_path):
    _, recs = _run(free12, tmp_path / "r.jsonl")
    G, info = check(recs, ds, "mock")
    assert all(ok for _, ok, _ in G) and info["free_request_mode"] == {"n-in-one-request": 36}
    bad = [{**r, "response_text": ""} for r in recs]
    assert not dict((g[0], g[1]) for g in check(bad, ds, "mock")[0])["free-form text never empty"]


def test_acceptance_file_matches_dataset(ds):
    p = ROOT / "outputs" / "phase3" / "sim" / "acceptance.json"
    if not p.exists():
        pytest.skip("acceptance not run")
    a = json.loads(p.read_text())
    assert a["dataset_content_sha"] == ds.manifest["content_sha"]


def test_prompts_are_sent_verbatim(ds, jobs):
    v = ds.variants.set_index("row_id")
    for j in jobs[::400]:
        assert j.prompt == v.loc[j.row_id, "prompt_mcq" if j.instrument == "mcq" else "prompt_free"]
        s = v.loc[j.row_id, "system_prompt"]
        t = j.prompt if not isinstance(s, str) else s + "\n\x1e\n" + j.prompt
        assert j.prompt_sha1 == hashlib.sha1(t.encode()).hexdigest()
