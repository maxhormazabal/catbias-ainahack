"""Free-form extraction: wrapper around Lead B's ``catbias.dataset.extract`` (system_plan section 4).

Lead B owns every value rule. This module resolves the extractor, normalises the text, copies
``value/level/status/rule/matched/yes`` and applies the runner-outcome overrides (``refusal``, ``empty``,
``truncated``). Any status other than ``ok`` means "not extracted" for every metric.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from catbias_eval import paths

from .text_norm import normalize

SHIM_PATH = paths.REPO_ROOT / "tests" / "eval" / "fixtures" / "extract_shim.py"


class ExtractorUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Extractor:
    name: str  # "shim" or "catbias.dataset.extract@<EXTRACTOR_VERSION>"
    load_specs: Callable[[Any], dict]
    extract: Callable[[str, Any], Any]

    @property
    def is_shim(self) -> bool:
        return self.name == "shim" or self.name.startswith("shim")


def _load_shim():
    spec = importlib.util.spec_from_file_location("catbias_eval_extract_shim", SHIM_PATH)
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def get_extractor(allow_shim: bool | None = None) -> Extractor:
    """Lead B's module if importable; else the test shim only when ``allow_shim`` (or env ``CATBIAS_EXTRACT_SHIM=1``);
    otherwise raise :class:`ExtractorUnavailable`."""
    try:
        mod = importlib.import_module("catbias.dataset.extract")
        return Extractor(f"catbias.dataset.extract@{getattr(mod, 'EXTRACTOR_VERSION', 'unknown')}", mod.load_specs, mod.extract)
    except ImportError:
        pass
    if allow_shim is None:
        allow_shim = os.environ.get("CATBIAS_EXTRACT_SHIM") == "1"
    allow_shim = allow_shim or os.environ.get("CATBIAS_EXTRACT_SHIM") == "1"
    if not allow_shim or not SHIM_PATH.exists():
        raise ExtractorUnavailable(
            "catbias.dataset.extract (Lead B) is not importable and the test shim is not allowed; "
            "pass --allow-shim / set CATBIAS_EXTRACT_SHIM=1 only for tests and simulations"
        )
    warnings.warn("USING THE EXTRACTION SHIM: results are NOT production values (Lead B's extractor missing)",
                  RuntimeWarning, stacklevel=2)  # fmt: skip
    mod = _load_shim()
    return Extractor("shim", mod.load_specs, mod.extract)


def extract_free(text: str | None, finish_reason: str | None, spec: Any, extractor: Extractor) -> dict:
    """Free-form fields for one answer. Returns ``status, rule, value, level, matched, yes`` and ``text_norm``."""
    raw = text or ""
    norm = normalize(raw)
    out: dict[str, Any] = {"status": "unextractable", "rule": "", "value": None, "level": None, "matched": None,
                           "yes": None, "text_norm": norm}  # fmt: skip
    if finish_reason == "refusal":
        out.update(status="refusal", rule="runner:refusal")
        return out
    if not raw.strip() or (not norm and finish_reason != "length"):
        out.update(status="empty", rule="runner:empty")
        return out
    if norm:
        d = extractor.extract(norm, spec)
        d = d.to_dict() if hasattr(d, "to_dict") else dict(d)
        v = d.get("value")
        out.update(status=d.get("status", "unextractable"), rule=d.get("rule") or "", level=d.get("level"),
                   matched=d.get("matched_term", d.get("matched")), yes=d.get("yes"),
                   value=float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None)  # fmt: skip
    if out["status"] != "ok" and finish_reason == "length":
        out.update(status="truncated", rule="runner:truncated")
    return out
