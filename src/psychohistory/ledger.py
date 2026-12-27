"""Append-only, hash-chained record of real forecasts. Editing the past breaks the chain."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path

from .sources import ROOT

PATH = ROOT / "ledger" / "forecasts.jsonl"
GENESIS = "0" * 64


class LedgerError(RuntimeError):
    pass


def _digest(e: dict) -> str:
    body = {k: v for k, v in e.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def read(path: Path = PATH) -> list[dict]:
    entries = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    prev = GENESIS
    for i, e in enumerate(entries):
        if e["prev"] != prev or e["hash"] != _digest(e):
            raise LedgerError(f"chain broken at entry {i}")
        prev = e["hash"]
    return entries


def _append(entry: dict, path: Path) -> dict:
    entries = read(path)
    entry |= {"at": datetime.now(UTC).isoformat(), "prev": entries[-1]["hash"] if entries else GENESIS}
    entry["hash"] = _digest(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def issue(id, question, p, baseline, resolves, source, model, path: Path = PATH, today: date | None = None):
    """Record a probability for a yes/no question that has not resolved yet."""
    if not (0 < p < 1 and 0 < baseline < 1):
        raise LedgerError("probabilities must be strictly between 0 and 1")
    if date.fromisoformat(resolves) <= (today or date.today()):
        raise LedgerError("resolution date is not in the future")
    if any(e["kind"] == "forecast" and e["id"] == id for e in read(path)):
        raise LedgerError(f"{id} already issued")
    return _append({"kind": "forecast", "id": id, "question": question, "p": p, "baseline": baseline,
                    "resolves": resolves, "source": source, "model": model}, path)


def resolve(id, outcome: bool, evidence: str, path: Path = PATH, today: date | None = None):
    entries = read(path)
    f = next((e for e in entries if e["kind"] == "forecast" and e["id"] == id), None)
    if f is None:
        raise LedgerError(f"unknown forecast {id}")
    if any(e["kind"] == "resolution" and e["id"] == id for e in entries):
        raise LedgerError(f"{id} already resolved")
    if (today or date.today()) < date.fromisoformat(f["resolves"]):
        raise LedgerError(f"{id} does not resolve until {f['resolves']}")
    return _append({"kind": "resolution", "id": id, "outcome": bool(outcome), "evidence": evidence}, path)


def score(path: Path = PATH) -> dict:
    entries = read(path)
    f = {e["id"]: e for e in entries if e["kind"] == "forecast"}
    done = [(f[e["id"]], e["outcome"]) for e in entries if e["kind"] == "resolution"]
    out = {"issued": len(f), "resolved": len(done)}
    if done:
        out["brier"] = sum((a["p"] - y) ** 2 for a, y in done) / len(done)
        out["brier_baseline"] = sum((a["baseline"] - y) ** 2 for a, y in done) / len(done)
    return out
