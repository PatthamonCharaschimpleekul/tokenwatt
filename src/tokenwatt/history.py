"""Append-only JSONL history of results, for before/after across sessions."""

from __future__ import annotations

import json
import os
from pathlib import Path


def _path() -> Path:
    home = Path(os.environ.get("TOKENWATT_HOME") or Path.home() / ".tokenwatt")
    return home / "history.jsonl"


def append(rec: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def read(limit: int = 20) -> list[dict]:
    p = _path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a torn write must not break history
    return out[-limit:] if limit else out
