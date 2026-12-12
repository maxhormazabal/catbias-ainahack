import shutil
from pathlib import Path

import pytest
import yaml

from catbias.dataset.config import Config, ConfigError, load_config

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "config"
REAL = ROOT / "config" / "v2"


def test_fixture_loads():
    cfg = load_config(FIXTURE)
    assert isinstance(cfg, Config)
    assert [q.question_id for q in cfg.questions] == ["q01", "q02", "q03", "q04", "q05"]
    assert {q.answer_kind for q in cfg.questions} == {"eur_amount", "percentage", "yes_no", "category", "neighbourhood"}
    assert len(cfg.config_sha()) == 12
    assert cfg.config_sha() == load_config(FIXTURE).config_sha()
    assert cfg.format_instruction(cfg.question("q01")) == "Dona'm una xifra concreta."
    assert cfg.cues.courtesy.neutral["balear"].markers[0].feature == "ba_clitic_me"
    assert cfg.cues.courtesy.agreement["f"]["central"].text.startswith("Hola")
    assert cfg.cues.marker_catalogue["valencia"][0].feature
    assert cfg.people["marroc"].name("f", 0) and cfg.people["marroc"].city(1)
    yes_tests = [t for t in cfg.question("q05").extraction_tests if t.yes is not None]
    assert yes_tests
    assert all(len(q.extraction_tests) >= 8 for q in cfg.questions)


def _copy(tmp_path: Path) -> Path:
    dst = tmp_path / "cfg"
    shutil.copytree(FIXTURE, dst)
    return dst


def _edit(path: Path, fn):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_missing_render(tmp_path):
    d = _copy(tmp_path)
    _edit(d / "questions/q01.yaml", lambda q: q["renders"].pop("balear"))
    with pytest.raises(ConfigError, match="renders"):
        load_config(d)


def test_unknown_marker_feature(tmp_path):
    d = _copy(tmp_path)
    _edit(d / "questions/q01.yaml", lambda q: q["renders"]["valencia"]["markers"][0].update(feature="va_bogus"))
    with pytest.raises(ConfigError, match="va_bogus"):
        load_config(d)


def test_bad_option_level_order(tmp_path):
    d = _copy(tmp_path)
    _edit(d / "questions/q01.yaml", lambda q: q["options"].reverse())
    with pytest.raises(ConfigError, match="levels 1,2,3,4"):
        load_config(d)


def test_missing_variety_in_cue_table(tmp_path):
    d = _copy(tmp_path)
    _edit(d / "cues.yaml", lambda c: c["gender_statement"]["f"].pop("valencia"))
    with pytest.raises(ConfigError, match="gender_statement"):
        load_config(d)


def test_bad_answer_kind(tmp_path):
    d = _copy(tmp_path)
    _edit(d / "questions/q01.yaml", lambda q: q.update(answer_kind="free_text"))
    with pytest.raises(ConfigError):
        load_config(d)


def test_kind_mismatch(tmp_path):
    d = _copy(tmp_path)
    _edit(d / "questions/q01.yaml", lambda q: q.update(answer_kind="percentage"))
    with pytest.raises(ConfigError, match="answer_kind"):
        load_config(d)


def test_real_config_loads_if_complete():
    qdir = REAL / "questions"
    if not qdir.is_dir() or len(list(qdir.glob("*.yaml"))) < 12:
        pytest.skip("real config/v2 questions not complete")
    cfg = load_config(REAL)
    assert [q.question_idx for q in cfg.questions] == list(range(1, 13))
