from __future__ import annotations

import argparse
import json

from . import ledger, load, sources


def main():
    ap = argparse.ArgumentParser(prog="psy", description="Psychohistory toolchain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, text in (("fetch", "download and pin datasets"), ("check", "parse datasets and report coverage")):
        sub.add_parser(cmd, help=text).add_argument("names", nargs="*", metavar="dataset")
    sub.add_parser("ledger", help="verify the forecast chain and score it")
    sub.add_parser("train", help="fit the unified model on everything known today")
    q = sub.add_parser("ask", help="probability of an event, e.g. psy ask coup Niger --within 5")
    q.add_argument("event", choices=["coup", "onset", "breakdown", "war", "violence", "displacement", "economy"])
    q.add_argument("place", help="a country, a region, or world")
    q.add_argument("--within", type=float, default=1, metavar="YEARS")
    q.add_argument("--at-least", type=float, metavar="SIZE", help="deaths, people displaced, or %% fall in GDP per person")
    q.add_argument("--countries", type=int, metavar="K", help="for groups: chance of at least K countries")
    a = ap.parse_args()
    if a.cmd in ("train", "ask"):
        from . import ask

        try:
            ask.train() if a.cmd == "train" else ask.report(a.place, a.event, int(a.within) if a.within == int(a.within) else a.within, a.at_least, a.countries)
        except ValueError as e:
            ap.error(str(e))
        return
    if a.cmd == "ledger":
        print(json.dumps(ledger.score(), indent=2))
        return
    if unknown := set(a.names) - set(sources.SOURCES):
        ap.error(f"unknown dataset: {', '.join(sorted(unknown))}")
    if a.cmd == "fetch":
        for k, v in sources.fetch(a.names).items():
            print(f"{k:20} {v['bytes'] / 1e6:8.1f} MB  {v['sha256'][:12]}")
        return
    for name in a.names or sources.SOURCES:
        df = load.load(name)
        if df.shape[0] == 0:
            raise SystemExit(f"{name}: parsed to zero rows")
        col = next((c for c in df.columns if c.lower() in ("year", "time", "startyear1")), None)
        span = f"{df[col].min()}-{df[col].max()}" if col else "?"
        print(f"{name:20} {df.shape[0]:>8} rows {df.shape[1]:>5} cols  {span}", flush=True)
