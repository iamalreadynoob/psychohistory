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
    a = ap.parse_args()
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
