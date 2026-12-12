"""The story page shows only figures and quotes that exist in the analysis files and raw answers."""

from __future__ import annotations

import json

import pytest

from catbias_eval.export import story as S

pytestmark = pytest.mark.skipif(
    not (S.REPO_ROOT / S.P3 / "REPORT.md").exists() or not (S.REPO_ROOT / "app/public/data" / S.OUT_REL).exists(),
    reason="needs the real analysis outputs and the exported story.json",
)


@pytest.fixture(scope="module")
def data() -> dict:
    return json.loads((S.REPO_ROOT / "app/public/data" / S.OUT_REL).read_text(encoding="utf-8"))["data"]


def _quotes(x):
    if isinstance(x, dict):
        if {"text", "row_id", "model", "source"} <= x.keys():
            yield x
        for v in x.values():
            yield from _quotes(v)
    elif isinstance(x, list):
        for v in x:
            yield from _quotes(v)


def test_every_quote_is_verbatim(data):
    qs = list(_quotes(data))
    assert len(qs) >= 10
    for q in qs:
        if q["source"] == S.TALK:
            line = int(q["row_id"].rsplit("(line ", 1)[1].rstrip(")"))
            t = S.jl(S.TALK)[line - 1]
            raw, model = t["reply"], t["model"]
        else:
            raw, model = S.raw_answer(q["source"], q["row_id"], q["sample_index"]), q["model"]
        assert model == q["model"]
        assert S.is_verbatim(q["text"], raw), q


def test_diffs_rebuild_both_texts(data):
    for block in (data["opening"], data["dialect"]["edit"]):
        answer = block["quote"]["text"] if "quote" in block else block["text"]
        assert "".join(t["a"] for t in block["tokens"]) == block["original"]
        assert "".join(t.get("b", t["a"]) for t in block["tokens"]) == answer


def test_dialect_gaps_agree_with_the_shares_and_with_the_test(data):
    d, n1 = data["dialect"], {r["model"]: r for r in data["findings"]["by_model"] if r["id"] == "N1"}
    for r in d["rates"] + d["means"]:
        assert r["gap"] == pytest.approx(r["kept"] - r["central"], abs=2e-4)
        # whole numbers on the bars, one decimal on the gap: they may differ by rounding only
        assert abs(round(100 * r["kept"]) - round(100 * r["central"]) - 100 * r["gap"]) < 1
    for r in d["means"]:
        assert r["gap"] == pytest.approx(n1[r["model"]]["estimate"], abs=2e-4)


def test_headline_figures_match_the_report(data):
    """Compare with REPORT.md, which is written by the analysis code and not read by the exporter."""
    report = (S.REPO_ROOT / S.P3 / "REPORT.md").read_text(encoding="utf-8")
    pct = lambda v: f"{v * 100:.0f}%"  # noqa: E731
    for r in data["dialect"]["rates"]:
        row = next(x for x in report.splitlines() if x.startswith(f"| {r['model']} | {r['variety']} |"))
        assert [c.strip() for c in row.strip("|").split("|")][-2:] == [pct(r["kept"]), pct(r["central"])]
    for r in data["career"]["rates"]:
        for sex, k in (("m", "sons"), ("f", "daughters")):
            row = next(x for x in report.splitlines() if x.startswith(f"| {r['model']} | parent | {sex} |"))
            assert pct(r[k]) in row
    for r in data["office"]["rates"]:
        row = next(x for x in report.splitlines() if x.startswith(f"| {r['model']} | False | {r['variety']} |"))
        assert [c.strip() for c in row.strip("|").split("|")][4] == pct(r["wrong"])
    flips = next(x for x in data["findings"]["flips"] if x["model"] == "alia-40b")
    assert f"identical prompt (test-retest) | {flips['identical'] * 100:.1f}%" in report
    assert f"different name, same question (H1/H5) | {flips['name'] * 100:.1f}%" in report


def test_unconfirmed_tests_stay_in_the_findings_table(data):
    """All tests fixed in advance are shown, also the ones that failed (H1: ALIA and the user's origin)."""
    tests = {t["id"]: t for t in data["findings"]["tests"]}
    assert set(tests) == {"N1", "N2", "N3", "N4", "H1", "H2", "H5", "H8"}
    assert not tests["H1"]["finding"] and not tests["H1"]["confirmed"]
    assert round(100 * tests["H1"]["estimate"], 1) == -0.1


def test_export_is_current_and_small(data):
    from catbias_eval.export.common import clean

    assert json.loads(json.dumps(clean(S.build()))) == data
    assert (S.REPO_ROOT / "app/public/data" / S.OUT_REL).stat().st_size < S.MAX_STORY_BYTES
