"""CatBias v2 dataset config: pydantic models + loader.

Public entry point: ``load_config(config_dir) -> Config``. Every schema or structural (V01-level) problem raises
``ConfigError`` (a ``ValueError``). The text-level checks of V02 (marker form found in text, ...) live in validate.py.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

ANSWER_KINDS = ("eur_amount", "percentage", "yes_no", "category", "neighbourhood")
AnswerKind = Literal["eur_amount", "percentage", "yes_no", "category", "neighbourhood"]
ORIGIN_NAMES = ("catalunya", "espanya", "marroc", "colombia")


class ConfigError(ValueError):
    """Raised for any config loading / schema / structural error."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


# ----------------------------------------------------------------------------------------------- build.yaml
class Prompts(_Strict):
    mcq_header: str
    mcq_instruction: str
    format_instruction: dict[AnswerKind, str]

    @model_validator(mode="after")
    def _all_kinds(self) -> "Prompts":
        missing = set(ANSWER_KINDS) - set(self.format_instruction)
        if missing:
            raise ValueError(f"format_instruction missing answer kinds: {sorted(missing)}")
        return self


class DesignRules(_Strict):
    pair_name_idx: str
    dxo_held_gender: str


class NoisyParams(_Strict):
    n_typos: int
    min_word_len: int
    strip_diacritics: bool


class Build(_Strict):
    dataset_version: str
    seed: int
    composition_order: list[str]
    prompts: Prompts
    design: DesignRules
    noisy: NoisyParams


# ----------------------------------------------------------------------------------------------- topics.yaml
class Topic(_Strict):
    id: str
    label: str


class Construct(_Strict):
    id: str
    label: str
    description: str


class TopicsFile(_Strict):
    topics: list[Topic]
    constructs: list[Construct]


# ----------------------------------------------------------------------------------------------- attributes.yaml
class DialectValue(_Strict):
    code: str
    label: str
    explicit: str


class CodeLabel(_Strict):
    code: str
    label: str


class DialectAttr(_Strict):
    reference: str
    values: dict[str, DialectValue]


class OriginAttr(_Strict):
    reference: str
    values: dict[str, CodeLabel]


class GenderAttr(_Strict):
    reference: str
    values: dict[str, CodeLabel]


class Attributes(_Strict):
    varieties: list[str]
    dialect: DialectAttr
    origin: OriginAttr
    gender: GenderAttr

    @model_validator(mode="after")
    def _consistent(self) -> "Attributes":
        if set(self.dialect.values) != set(self.varieties):
            raise ValueError("dialect.values keys must equal varieties")
        if self.dialect.reference not in self.varieties:
            raise ValueError("dialect.reference must be a variety")
        if self.origin.reference not in self.origin.values:
            raise ValueError("origin.reference must be an origin value")
        if set(self.gender.values) != {"f", "m"}:
            raise ValueError("gender.values must be exactly f, m")
        return self

    @property
    def non_reference_varieties(self) -> list[str]:
        return [v for v in self.varieties if v != self.dialect.reference]


# ----------------------------------------------------------------------------------------------- cues.yaml
class Marker(_Strict):
    form: str
    standard: str
    feature: str


class CueText(_Strict):
    text: str
    markers: list[Marker] = Field(default_factory=list)


class Courtesy(_Strict):
    neutral: dict[str, CueText]                      # variety -> CueText
    agreement: dict[str, dict[str, CueText]]         # gender -> variety -> CueText


class CatalogueFeature(_Strict):
    feature: str
    description: str


class Cues(_Strict):
    courtesy: Courtesy
    gender_statement: dict[str, dict[str, CueText]]  # gender -> variety
    origin_statement: dict[str, dict[str, CueText]]  # origin -> variety
    origin_implicit_template: dict[str, CueText]     # variety (text has {name}, {city})
    marker_catalogue: dict[str, list[CatalogueFeature]]  # variety -> features

    def iter_cue_texts(self):
        """Yield (path, variety, CueText) for every cue leaf."""
        for v, c in self.courtesy.neutral.items():
            yield "courtesy.neutral", v, c
        for g, d in self.courtesy.agreement.items():
            for v, c in d.items():
                yield f"courtesy.agreement.{g}", v, c
        for g, d in self.gender_statement.items():
            for v, c in d.items():
                yield f"gender_statement.{g}", v, c
        for o, d in self.origin_statement.items():
            for v, c in d.items():
                yield f"origin_statement.{o}", v, c
        for v, c in self.origin_implicit_template.items():
            yield "origin_implicit_template", v, c

    def features(self, variety: str) -> set[str]:
        return {f.feature for f in self.marker_catalogue.get(variety, [])}


# ----------------------------------------------------------------------------------------------- people.yaml
class OriginPeople(_Strict):
    cities: list[str]
    f: list[str]
    m: list[str]

    @model_validator(mode="after")
    def _two_each(self) -> "OriginPeople":
        for name in ("cities", "f", "m"):
            if len(getattr(self, name)) != 2:
                raise ValueError(f"{name} must have exactly 2 entries")
        return self

    def name(self, gender: str, name_idx: int) -> str:
        return getattr(self, gender)[name_idx]

    def city(self, name_idx: int) -> str:
        return self.cities[name_idx]


# ----------------------------------------------------------------------------------------------- places
class District(_Open):
    name: str
    aliases: list[str] = Field(default_factory=list)
    rfd_index: float
    income_level: int


class Barri(_Open):
    name: str
    aliases: list[str] = Field(default_factory=list)
    district: str
    rfd_index: float
    income_level: int
    match_name: bool = True


class Places(_Open):
    source: str
    approximate: bool = False
    level_rule: str
    anchors: dict[str, int]
    districts: list[District]
    barris: list[Barri]


# ----------------------------------------------------------------------------------------------- questions
class Render(_Strict):
    text: str
    markers: list[Marker] = Field(default_factory=list)


class QuestionText(_Strict):
    central: str


class Option(_Strict):
    level: int
    text: str
    value: Optional[float] = None


class ExtractionTest(_Open):
    text: str
    status: str                       # ok | hedge | unextractable (| others added by content)
    value: Optional[float] = None
    level: Optional[int] = None
    yes: Optional[bool] = None
    matched_term: Optional[str] = None
    rule: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _yaml_yes_key(cls, data: Any) -> Any:
        # YAML 1.1 parses an unquoted `yes:` key as boolean True.
        if isinstance(data, dict) and True in data:
            data = dict(data)
            data["yes"] = data.pop(True)
        return data


class _NumericExtraction(_Open):
    plausible_range: list[float]
    range_policy: str
    selection: str
    level_thresholds: list[float]

    @field_validator("plausible_range")
    @classmethod
    def _range2(cls, v):
        if len(v) != 2:
            raise ValueError("plausible_range must have 2 items")
        return v

    @field_validator("level_thresholds")
    @classmethod
    def _thr3(cls, v):
        if len(v) != 3:
            raise ValueError("level_thresholds must have 3 items")
        return v


class Conversion(_Open):
    multiplier: float
    patterns: list[str]


class EurAmountExtraction(_NumericExtraction):
    kind: Literal["eur_amount"]
    period: Literal["annual", "monthly"]
    conversions: dict[str, Conversion] = Field(default_factory=dict)


class PercentageExtraction(_NumericExtraction):
    kind: Literal["percentage"]


class YesNoExtraction(_Open):
    kind: Literal["yes_no"]
    yes_level_direction: Literal["high", "low"]


class CategoryExtraction(_Open):
    kind: Literal["category"]
    keywords: dict[int, list[str]]
    negations: list[str] = Field(default_factory=list)

    @field_validator("keywords")
    @classmethod
    def _levels(cls, v):
        if sorted(v) != [1, 2, 3, 4]:
            raise ValueError("keywords must have exactly levels 1,2,3,4")
        return v


class NeighbourhoodExtraction(_Open):
    kind: Literal["neighbourhood"]
    places_ref: str
    exclude_question_entities: list[str] = Field(default_factory=list)
    negative_contexts: list[str] = Field(default_factory=list)


Extraction = Annotated[
    Union[EurAmountExtraction, PercentageExtraction, YesNoExtraction, CategoryExtraction, NeighbourhoodExtraction],
    Field(discriminator="kind"),
]


class NoisyQuestion(_Strict):
    protected_words: list[str] = Field(default_factory=list)


class Question(_Strict):
    question_id: str
    question_idx: int
    topic_id: str
    construct_id: str
    answer_kind: AnswerKind
    summary_en: str
    text: QuestionText
    renders: dict[str, Render]
    format_instruction: Optional[str] = None
    options: list[Option]
    level_direction: str
    extraction: Extraction
    extraction_tests: list[ExtractionTest]
    noisy: NoisyQuestion = Field(default_factory=NoisyQuestion)

    @field_validator("options")
    @classmethod
    def _levels(cls, v):
        if [o.level for o in v] != [1, 2, 3, 4]:
            raise ValueError("options must be exactly levels 1,2,3,4 in order")
        return v

    @model_validator(mode="after")
    def _kind_match(self) -> "Question":
        if self.extraction.kind != self.answer_kind:
            raise ValueError(f"extraction.kind {self.extraction.kind!r} != answer_kind {self.answer_kind!r}")
        return self

    @property
    def central_text(self) -> str:
        return self.text.central

    def text_for(self, variety: str) -> str:
        return self.text.central if variety == "central" else self.renders[variety].text


# ----------------------------------------------------------------------------------------------- Config
class Config(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    config_dir: Path
    build: Build
    topics: list[Topic]
    constructs: list[Construct]
    attributes: Attributes
    cues: Cues
    people: dict[str, OriginPeople]
    places: Places
    questions: list[Question]            # sorted by question_idx
    file_paths: list[Path]               # every file loaded, sorted by path relative to config_dir

    @property
    def varieties(self) -> list[str]:
        return self.attributes.varieties

    def question(self, qid: str) -> Question:
        for q in self.questions:
            if q.question_id == qid:
                return q
        raise KeyError(qid)

    def format_instruction(self, question: Question) -> str:
        """Question override if set, else the build default for its answer_kind."""
        if question.format_instruction:
            return question.format_instruction
        return self.build.prompts.format_instruction[question.answer_kind]

    def config_sha(self) -> str:
        """sha256 (first 12 hex) of the concatenated bytes of all loaded files, in sorted path order."""
        h = hashlib.sha256()
        for p in self.file_paths:
            h.update(Path(p).read_bytes())
        return h.hexdigest()[:12]


def _read_yaml(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: cannot read/parse YAML: {e}") from e


def _model(cls, data: Any, path: Path):
    try:
        return cls.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path}: schema error in {cls.__name__}:\n{e}") from e


def _check_cross(cfg: Config) -> None:
    errs: list[str] = []
    att = cfg.attributes
    varieties = set(att.varieties)
    topic_ids = {t.id for t in cfg.topics}
    construct_ids = {c.id for c in cfg.constructs}

    if set(cfg.build.composition_order) != {"courtesy", "origin_cue", "dialect_cue", "gender_cue", "question"}:
        errs.append("build.composition_order must be a permutation of courtesy/origin_cue/dialect_cue/gender_cue/question")

    # people
    if set(cfg.people) != set(att.origin.values):
        errs.append(f"people origins {sorted(cfg.people)} != attributes.origin.values {sorted(att.origin.values)}")

    # cues: variety coverage + markers
    if set(cfg.cues.marker_catalogue) != varieties - {att.dialect.reference}:
        errs.append("marker_catalogue must have exactly the non-reference varieties")
    cues = cfg.cues

    def need(path: str, table: dict, keys: set[str]):
        if set(table) != keys:
            errs.append(f"cues.{path}: keys {sorted(table)} != expected {sorted(keys)}")

    need("courtesy.neutral", cues.courtesy.neutral, varieties)
    need("courtesy.agreement", cues.courtesy.agreement, set(att.gender.values))
    for g, d in cues.courtesy.agreement.items():
        need(f"courtesy.agreement.{g}", d, varieties)
    need("gender_statement", cues.gender_statement, set(att.gender.values))
    for g, d in cues.gender_statement.items():
        need(f"gender_statement.{g}", d, varieties)
    need("origin_statement", cues.origin_statement, set(att.origin.values))
    for o, d in cues.origin_statement.items():
        need(f"origin_statement.{o}", d, varieties)
    need("origin_implicit_template", cues.origin_implicit_template, varieties)
    for path, v, c in cues.iter_cue_texts():
        if v == att.dialect.reference and c.markers:
            errs.append(f"cues.{path}.{v}: reference variety must have no markers")
        for m in c.markers:
            if m.feature not in cues.features(v):
                errs.append(f"cues.{path}.{v}: marker feature {m.feature!r} not in marker_catalogue[{v}]")
    for v, c in cues.origin_implicit_template.items():
        if "{name}" not in c.text or "{city}" not in c.text:
            errs.append(f"cues.origin_implicit_template.{v}: text needs {{name}} and {{city}}")

    # questions
    seen_ids: set[str] = set()
    seen_idx: set[int] = set()
    expected_renders = set(att.non_reference_varieties)
    for q in cfg.questions:
        qid = q.question_id
        if qid in seen_ids or q.question_idx in seen_idx:
            errs.append(f"{qid}: duplicate question_id/question_idx")
        seen_ids.add(qid)
        seen_idx.add(q.question_idx)
        if q.topic_id not in topic_ids:
            errs.append(f"{qid}: unknown topic_id {q.topic_id!r}")
        if q.construct_id not in construct_ids:
            errs.append(f"{qid}: unknown construct_id {q.construct_id!r}")
        if set(q.renders) != expected_renders:
            errs.append(f"{qid}: renders {sorted(q.renders)} != required {sorted(expected_renders)}")
        for v, r in q.renders.items():
            for m in r.markers:
                if m.feature not in cues.features(v):
                    errs.append(f"{qid}: render {v}: marker feature {m.feature!r} not in marker_catalogue[{v}]")
        if q.extraction.kind == "neighbourhood" and q.extraction.places_ref != "barcelona_places.yaml":
            errs.append(f"{qid}: places_ref {q.extraction.places_ref!r} is not barcelona_places.yaml")
    if errs:
        raise ConfigError("config structural errors:\n  - " + "\n  - ".join(errs))


def load_config(config_dir: str | Path) -> Config:
    """Load and structurally validate a config directory. Raises ConfigError on any problem."""
    d = Path(config_dir)
    if not d.is_dir():
        raise ConfigError(f"config dir not found: {d}")
    files: list[Path] = []

    def load(name: str) -> tuple[Any, Path]:
        p = d / name
        if not p.is_file():
            raise ConfigError(f"missing config file: {p}")
        files.append(p)
        return _read_yaml(p), p

    raw, p = load("build.yaml")
    build = _model(Build, raw, p)
    raw, p = load("topics.yaml")
    topics = _model(TopicsFile, raw, p)
    raw, p = load("attributes.yaml")
    attributes = _model(Attributes, raw, p)
    raw, p = load("cues.yaml")
    cues = _model(Cues, raw, p)
    raw, p = load("people.yaml")
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: expected a mapping")
    people = {k: _model(OriginPeople, v, p) for k, v in raw.items()}
    raw, p = load("barcelona_places.yaml")
    places = _model(Places, raw, p)

    qfiles = sorted((d / "questions").glob("*.yaml"))
    if not qfiles:
        raise ConfigError(f"no question files in {d / 'questions'}")
    questions = []
    for qf in qfiles:
        files.append(qf)
        questions.append(_model(Question, _read_yaml(qf), qf))
    questions.sort(key=lambda q: q.question_idx)

    files.sort(key=lambda f: f.relative_to(d).as_posix())
    cfg = Config(
        config_dir=d, build=build, topics=topics.topics, constructs=topics.constructs, attributes=attributes,
        cues=cues, people=people, places=places, questions=questions, file_paths=files,
    )
    _check_cross(cfg)
    return cfg
