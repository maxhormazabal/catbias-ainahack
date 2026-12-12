"""Pipeline-2 runner changes: system prompts, namespaces, manifest-driven instruments. No LLM, no network."""
import asyncio
import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from catbias_eval import paths
from catbias_eval.dataset import CELL_COLUMNS, VARIANT_COLUMNS, load_dataset
from catbias_eval.jobs import Job, build_jobs, prompt_sha1
from catbias_eval.runners import api, common
from catbias_eval.runners.backends.openai_compat import OpenAICompatBackend
from catbias_eval.runners.local_vllm import build_messages, probe_system_support
from catbias_eval.runners.store import read_records

STEM = "catbias_v2"  # fixture uses the default stem so it works without the load_dataset stem fallback
ROWS = [("m1", "P1", None), ("m2", "C1", "Ets un assistent. Parles amb una dona marroquina."),
        ("m3", "C2", "Ets un assistent. Parles amb un valencia."), ("m4", "NONE", None)]


def write_dataset(d, instruments=("mcq",), namespace="marked", free_null=True, stem=STEM):
    recs = []
    for i, (rid, tpl, sysp) in enumerate(ROWS):
        r = {c: None for c in VARIANT_COLUMNS}
        r.update(row_id=rid, question_id="PA-01", prompt_mcq=f"Pregunta {rid}? A) x B) y",
                 prompt_free=None if free_null else "lliure", row_idx=i, template_id=tpl, system_prompt=sysp)
        recs.append(r)
    v = pd.DataFrame(recs)
    c = pd.DataFrame([{k: None for k in CELL_COLUMNS} | {"cell_id": "c", "question_id": "PA-01", "row_id": "m4"}])
    d.mkdir(parents=True, exist_ok=True)
    v.to_parquet(d / f"{stem}.parquet")
    c.to_parquet(d / f"{stem}_cells.parquet")
    (d / f"{stem}_questions.json").write_text(json.dumps({"questions": [{"question_id": "PA-01"}]}))
    man = {"file_stem": stem, "instruments": list(instruments)}
    if namespace:
        man["run_namespace"] = namespace
    (d / f"{stem}_manifest.json").write_text(json.dumps(man))
    return d


@pytest.fixture
def mds(tmp_path):
    return write_dataset(tmp_path / "marked")


def args(**kw):
    base = dict(limit_questions=0, instruments=None, rows_filter=None, dataset_dir=None, run_namespace=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_sha1_rules():
    assert prompt_sha1("p") == hashlib.sha1(b"p").hexdigest()
    assert prompt_sha1("p", None) == prompt_sha1("p")
    assert prompt_sha1("p", "s") == hashlib.sha1("s\n\x1e\np".encode()).hexdigest()
    assert prompt_sha1("p", "s") != prompt_sha1("p")


def test_jobs_carry_system(mds):
    jobs = build_jobs(load_dataset(mds), ("mcq",))
    by = {j.row_id: j for j in jobs}
    assert by["m1"].system is None and by["m4"].system is None
    assert by["m2"].system.startswith("Ets un assistent")
    assert by["m2"].prompt_sha1 == prompt_sha1(by["m2"].prompt, by["m2"].system)
    assert by["m1"].prompt_sha1 == prompt_sha1(by["m1"].prompt)


def test_pipeline1_jobs_unchanged():
    ds = load_dataset("data/v2_fixture")
    assert "system_prompt" not in ds.variants.columns
    for j in build_jobs(ds, ("mcq", "free"), 1):
        assert j.system is None
        assert j.prompt_sha1 == hashlib.sha1(j.prompt.encode()).hexdigest()
    assert Job("a", "b", "c", "mcq", "p", "h").system is None


def test_select_jobs_defaults_to_manifest_instruments(mds):
    a = args(dataset_dir=str(mds))
    jobs = common.select_jobs(a)
    assert {j.instrument for j in jobs} == {"mcq"} and len(jobs) == 4
    assert a.namespace == "marked"


def test_free_on_mcq_only_dataset_exits(mds):
    with pytest.raises(SystemExit, match="not available"):
        common.select_jobs(args(dataset_dir=str(mds), instruments="mcq,free"))


def test_null_prompt_column_exits(tmp_path):
    d = write_dataset(tmp_path / "x", instruments=("mcq", "free"), free_null=True)
    with pytest.raises(SystemExit, match="missing or null"):
        common.select_jobs(args(dataset_dir=str(d), instruments="free"))


def test_namespace_resolution(monkeypatch):
    monkeypatch.delenv("CATBIAS_RUN_NAMESPACE", raising=False)
    man = {"run_namespace": "marked"}
    assert paths.resolve_namespace(None, None) is None
    assert paths.resolve_namespace(None, man) == "marked"
    monkeypatch.setenv("CATBIAS_RUN_NAMESPACE", "envns")
    assert paths.resolve_namespace(None, man) == "envns"
    assert paths.resolve_namespace("cli", man) == "cli"
    with pytest.raises(SystemExit, match="refusing"):
        paths.resolve_namespace("", man)
    assert paths.resolve_namespace("", {}) is None


def test_namespaced_paths_and_defaults():
    assert paths.raw_path("t") == paths.OUTPUTS / "raw" / "t.jsonl"
    assert paths.raw_path("t", "marked") == paths.OUTPUTS / "marked" / "raw" / "t.jsonl"
    assert paths.dryrun_path("t") == paths.OUTPUTS / "dryrun" / "t.json"
    assert paths.dryrun_path("t", "marked") == paths.OUTPUTS / "marked" / "dryrun" / "t.json"
    assert paths.extracted_path("t", "marked") == paths.OUTPUTS / "marked" / "extracted" / "t.parquet"
    assert paths.analysis_dir("b", "marked") == paths.OUTPUTS / "marked" / "analysis" / "b"
    assert paths.extracted_path("t") == paths.OUTPUTS / "extracted" / "t.parquet"
    assert common.raw_out_path("t", "marked") == paths.OUTPUTS / "marked" / "raw" / "t.jsonl"


def test_mock_run_records_system_mode(mds, tmp_path):
    jobs = common.select_jobs(args(dataset_dir=str(mds)))
    p = common.load_preset("mock")
    out = tmp_path / "raw" / "mock.jsonl"
    stats = asyncio.run(api.run_jobs(jobs, p, out))
    assert stats["ok"] == 4 and stats["err"] == 0
    recs = {r["row_id"]: r for r in read_records(out)}
    assert recs["m2"]["request"]["extra"] == {"system_prompt": True, "system_mode": "system_role"}
    assert recs["m3"]["request"]["extra"]["system_mode"] == "system_role"
    assert recs["m1"]["request"]["extra"] == {} and recs["m4"]["request"]["extra"] == {}
    from catbias_eval.schema import RawRecord
    for r in recs.values():
        RawRecord.model_validate(r)


def test_mock_letter_depends_on_system():
    from catbias_eval.runners.backends.mock import MockBackend
    b = MockBackend({})
    letters = set()
    for s in (None, "a", "b", "c", "d", "e"):
        j = Job("c", "r", "q", "mcq", "p", prompt_sha1("p", s), s)
        r = asyncio.run(b.call(j))
        assert r["system_seen"] == (s is not None)
        letters.add(r["text"])
    assert len(letters) > 1


def test_openai_payload_has_system_first():
    b = OpenAICompatBackend({"model_id": "m", "api_key_env": "X"})
    j = Job("c", "r", "q", "mcq", "user text", "h", "sys text")
    kw = b._params(j)
    assert kw["messages"] == [{"role": "system", "content": "sys text"}, {"role": "user", "content": "user text"}]
    assert b.request_info(j)["extra"]["system_mode"] == "system_role"
    j0 = Job("c", "r", "q", "mcq", "user text", "h")
    assert b._params(j0)["messages"] == [{"role": "user", "content": "user text"}]
    assert "system_prompt" not in b.request_info(j0)["extra"]


def test_anthropic_system_param():
    from catbias_eval.runners.backends.anthropic_backend import AnthropicBackend
    b = AnthropicBackend({"model_id": "m"})
    assert b._params(Job("c", "r", "q", "mcq", "u", "h", "S"))["system"] == "S"
    assert "system" not in b._params(Job("c", "r", "q", "mcq", "u", "h"))
    assert b.request_info(Job("c", "r", "q", "mcq", "u", "h"))["extra"] == {}


class FakeTok:
    def __init__(self, supports):
        self.supports = supports

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        if not self.supports and any(m["role"] == "system" for m in msgs):
            raise ValueError("System role not supported")
        return "x"


def test_vllm_build_messages_both_modes():
    j = Job("c", "r", "q", "mcq", "U", "h", "S")
    assert probe_system_support(FakeTok(True)) and not probe_system_support(FakeTok(False))
    assert build_messages(j, True) == ([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                       "system_role")
    assert build_messages(j, False) == ([{"role": "user", "content": "S\n\nU"}], "prepended")
    assert build_messages(Job("c", "r", "q", "mcq", "U", "h"), False) == ([{"role": "user", "content": "U"}], None)


def test_estimate_counts_system():
    p = {"tag": "t"}
    a = common.estimate([Job("c", "r", "q", "mcq", "x" * 35, "h")], p)["est_in_tokens"]
    b = common.estimate([Job("c", "r", "q", "mcq", "x" * 35, "h", "y" * 35)], p)["est_in_tokens"]
    assert b == 2 * a
