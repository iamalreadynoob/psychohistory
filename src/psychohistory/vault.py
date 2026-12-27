"""The holdout. Outcomes after DEV_END stay hidden until a frozen model is tested, once."""
from __future__ import annotations

import json
from datetime import UTC, datetime

from .sources import ROOT

DEV_END = 2018
LOG = ROOT / "ledger" / "vault_log.jsonl"


class VaultError(RuntimeError):
    pass


def dev_view(df, horizon, time="time"):
    """Rows whose outcomes resolve inside the development period."""
    return df[df[time] + horizon <= DEV_END]


def open_vault(df, experiment, commit, log=None):
    """Return the full data. One opening per experiment, permanently logged."""
    log = log or LOG
    if not (experiment and commit):
        raise VaultError("name the experiment and the commit that froze the model")
    past = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    if any(e["experiment"] == experiment for e in past):
        raise VaultError(f"{experiment} already used its holdout test")
    log.parent.mkdir(parents=True, exist_ok=True)
    entry = {"experiment": experiment, "commit": commit, "at": datetime.now(UTC).isoformat(), "opening": len(past) + 1}
    with log.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return df
