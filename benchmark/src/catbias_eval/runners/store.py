"""Append-only JSONL raw store with resume support (results_schema §1)."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


class PromptDrift(RuntimeError):
    """A stored successful record has a prompt_sha1 different from the current job's."""


def new_batch_id() -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_records(path) -> list[dict]:
    """All parseable records; a truncated/corrupt line (crash mid-write) is skipped."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_done(path, jobs, allow_drift: bool = False) -> set[str]:
    """call_ids already completed: error is None and prompt_sha1 matches the current job.

    A successful record whose prompt_sha1 differs from the job's raises PromptDrift unless allow_drift
    (then that call is simply considered not done and is rerun).
    """
    sha = {j.call_id: j.prompt_sha1 for j in jobs}
    done, drifted = set(), []
    for r in read_records(path):
        cid = r.get("call_id")
        if r.get("error") is not None or cid not in sha:
            continue
        if r.get("prompt_sha1") == sha[cid]:
            done.add(cid)
        else:
            drifted.append(cid)
    drifted = [c for c in dict.fromkeys(drifted) if c not in done]  # superseded by a matching rerun: fine
    if drifted and not allow_drift:
        raise PromptDrift(f"{len(drifted)} stored records have a different prompt_sha1 "
                          f"(e.g. {drifted[0]}); dataset drifted. Use --allow-drift to rerun them.")
    return done


class Store:
    """Append-only JSONL writer, flushed per line."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_nl = False
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb") as f:
                f.seek(-1, 2)
                needs_nl = f.read(1) != b"\n"
        self._f = open(self.path, "a", encoding="utf-8")
        if needs_nl:  # a crash left a partial last line: isolate it
            self._f.write("\n")

    def append(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
