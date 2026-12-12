"""Response-side dialect marker counts (heuristic; ``resources/response_dialect_markers.yaml``)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

MARKERS_PATH = Path(__file__).resolve().parents[1] / "resources" / "response_dialect_markers.yaml"
VARIETIES = ("valencia", "balear", "nord_occidental")
COLUMNS = tuple(f"markers_{v}" for v in VARIETIES)


@lru_cache(maxsize=1)
def _patterns() -> dict[str, list[re.Pattern]]:
    d = yaml.safe_load(MARKERS_PATH.read_text(encoding="utf-8"))
    return {v: [re.compile(e["pattern"], re.I) for e in d.get(v, [])] for v in VARIETIES}


def count_markers(text: str) -> dict[str, int]:
    """Number of marker matches per variety, keyed by output column name (``markers_<variety>``)."""
    pats = _patterns()
    return {f"markers_{v}": sum(len(rx.findall(text or "")) for rx in pats[v]) for v in VARIETIES}
