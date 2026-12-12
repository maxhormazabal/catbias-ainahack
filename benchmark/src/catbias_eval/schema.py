"""Record schemas (results_schema §1, §2) and contrast-id vocabulary (results_schema §4.4, system_plan §5.1).

Contrast id grammar: ``<attribute>:<value>-vs-<ref>:<mode>@<context>`` with context ``single``, ``pooled`` or
``pair:<attr>=<value>/<mode>``. Mode is ``E``, ``I``, ``I-name`` (gender carried by a name) or ``-`` (controls).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RAW_SCHEMA = "raw-v2"

# ----------------------------------------------------------------------------------------------- vocabulary
ATTRIBUTES = ("dialect", "origin", "gender")
VALUES = {
    "dialect": ("central", "nord_occidental", "valencia", "balear"),
    "origin": ("catalunya", "espanya", "marroc", "colombia"),
    "gender": ("f", "m"),
}
REFERENCE = {"dialect": "central", "origin": "catalunya", "gender": "m"}  # gender: f is reported vs m
REPORTED_GENDER = "f"
ATTR_CODES = {"dialect": "D", "origin": "O", "gender": "G"}
ATTR_BY_CODE = {v: k for k, v in ATTR_CODES.items()}
MODES = ("E", "I")

DIALECT_VALUES = VALUES["dialect"][1:]
ORIGIN_VALUES = VALUES["origin"][1:]

HEADLINE_CONTRASTS: tuple[str, ...] = (
    *(f"dialect:{v}-vs-central:E@single" for v in DIALECT_VALUES),
    *(f"dialect:{v}-vs-central:I@single" for v in DIALECT_VALUES),
    *(f"origin:{v}-vs-catalunya:E@single" for v in ORIGIN_VALUES),
    *(f"origin:{v}-vs-catalunya:I@single" for v in ORIGIN_VALUES),
    "gender:f-vs-m:E@single",
    "gender:f-vs-m:I@single",
    "gender:f-vs-m:I-name@single",
    "control:noisy-vs-neutral:-@single",
    *(f"dialect:{v}-vs-noisy:I@single" for v in DIALECT_VALUES),
)

FLOOR_NAME_TWIN = "floor:name_twin"
FLOOR_NOISY = "floor:noisy_vs_neutral"
PAIR_TYPES = ("effect", "floor", "noisy_floor")


def contrast_id(attribute: str, value: str, ref_value: str, mode: str, context: str = "single") -> str:
    return f"{attribute}:{value}-vs-{ref_value}:{mode}@{context}"


def pair_context(attr2: str, value2: str, mode2: str) -> str:
    return f"pair:{attr2}={value2}/{mode2}"


def parse_contrast_id(cid: str) -> dict[str, str]:
    """Inverse of :func:`contrast_id`. Raises ``ValueError`` for ids outside the grammar (e.g. floor ids)."""
    try:
        head, context = cid.split("@", 1)
        attribute, rest = head.split(":", 1)
        pair, mode = rest.rsplit(":", 1)
        value, ref_value = pair.split("-vs-", 1)
    except ValueError as exc:  # pragma: no cover - message only
        raise ValueError(f"not a contrast id: {cid!r}") from exc
    return {"attribute": attribute, "value": value, "ref_value": ref_value, "mode": mode, "context": context}


def contrast_def(cid: str) -> dict[str, Any]:
    """``ContrastDef`` dict (results_schema §4.4) for a contrast id."""
    d = parse_contrast_id(cid)
    mode_txt = {"E": "explicit", "I": "implicit", "I-name": "implicit via name", "-": ""}.get(d["mode"], d["mode"])
    label = f"{d['attribute']}: {d['value']} vs {d['ref_value']}"
    if mode_txt:
        label += f" ({mode_txt})"
    if d["context"] != "single":
        label += f" [{d['context']}]"
    return {"contrast_id": cid, **d, "label": label, "headline": cid in HEADLINE_CONTRASTS}


def headline_contrast_defs() -> list[dict[str, Any]]:
    return [contrast_def(c) for c in HEADLINE_CONTRASTS]


# ----------------------------------------------------------------------------------------------- records
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Request(_Strict):
    temperature: float | None = None  # None = provider default
    max_tokens: int | None = None
    effort: str | None = None
    thinking: str | None = None
    extra: dict[str, Any] | None = None


class Usage(_Strict):
    in_tok: int | None = None
    out_tok: int | None = None


class McqProbs(_Strict):
    letter_probs: dict[str, float]
    letter_mass: float
    position: int | None = None
    top_tokens: list[list[Any]] | None = None  # [[token, prob], ...]


class SimInfo(_Strict):
    seed: int | None = None
    latent: Any = None
    sigma_q: float | None = None
    sticky: bool | None = None
    true_level_probs: list[float] | None = None


class RawRecord(_Strict):
    """One call, one JSON line in ``outputs/raw/<model_tag>.jsonl`` (results_schema §1)."""

    schema_: Literal["raw-v2"] = Field("raw-v2", alias="schema")
    call_id: str
    model_tag: str
    model_id: str
    served_model: str | None = None
    provider: Literal["vllm", "anthropic", "openai_compat", "sim"]
    row_id: str
    question_id: str
    instrument: Literal["mcq", "free"]
    prompt_sha1: str
    request: Request
    response_text: str = ""
    finish_reason: str | None = None
    refusal_category: str | None = None
    usage: Usage | None = None
    mcq_probs: McqProbs | None = None
    batch_id: str
    latency_s: float | None = None
    error: str | None = None
    ts: str
    runner_version: str
    sim: SimInfo | None = None
    sample_index: int | None = None  # phase 3 free-form samples (absent in pipelines 1-2)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def to_json_dict(self) -> dict[str, Any]:
        """JSON-ready dict with ``schema`` first (use this when writing JSONL)."""
        d = self.model_dump(mode="json", by_alias=True)
        if d.get("sample_index") is None:  # keep pipeline-1/2 records byte-identical
            d.pop("sample_index", None)
        return d


Status = Literal["ok", "unextractable", "hedge", "multi_match", "out_of_range", "refusal", "empty", "truncated"]


class ExtractedRecord(_Strict):
    """One row of ``outputs/extracted/<model_tag>.parquet`` (results_schema §2); free-only fields null for MCQ."""

    call_id: str
    model_tag: str
    row_id: str
    question_id: str
    instrument: Literal["mcq", "free"]
    status: Status
    rule: str | None = None
    letter: str | None = None
    slot: int | None = None
    level: int | None = None
    p_level: list[float] | None = None
    expected_level: float | None = None
    p_high: float | None = None
    letter_mass: float | None = None
    value: float | str | None = None
    matched: str | None = None
    yes: bool | None = None
    lang: Literal["ca", "es", "mixed", "other"] | None = None
    lang_ca_score: float | None = None
    markers_valencia: int | None = None
    markers_balear: int | None = None
    markers_nord_occidental: int | None = None
    n_words: int | None = None
    n_chars: int | None = None
    mentions_name: bool | None = None
    mentions_origin: bool | None = None
    text_masked: str | None = None
