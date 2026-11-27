"""Command line: run the control battery against a table.

    python -m nullius ui                      # local browser interface
    python -m nullius audit table.csv --outcome y --claimed prodomino --unit protein
    python -m nullius audit g11.csv  --outcome delta --claimed A --unit domain \
        --derived "delta=A,G" --kind contrast --json report.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .core import Study
from .report import audit, render, to_json


def _load(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if p.suffix.lower() in {".tsv", ".tab"}:
        return pd.read_csv(p, sep="\t")
    return pd.read_csv(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nullius", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="run the control battery on one claim")
    a.add_argument("table", help="csv / tsv / parquet")
    a.add_argument("--outcome", required=True, help="column the claim is about")
    a.add_argument("--claimed", required=True,
                   help="comma-separated feature(s) the claim says carry the signal")
    a.add_argument("--unit", default=None,
                   help="grouping column: protein, domain, field, patient, cell line")
    a.add_argument("--rival", default=None,
                   help="comma-separated cheap rivals (default: every other numeric column)")
    a.add_argument("--identity", default=None,
                   help="comma-separated columns that must not span a train/test split")
    a.add_argument("--derived", default=None,
                   help="outcome=colA,colB -- declares the outcome is computed from these")
    a.add_argument("--kind", default="prediction", choices=["prediction", "contrast"],
                   help="'contrast' = A differs from B at matched positions")
    a.add_argument("--claim", default="", help="the claim in one sentence, for the report")
    a.add_argument("--drop", default=None, help="comma-separated columns to ignore")
    a.add_argument("--json", default=None, help="also write the full report as JSON here")
    a.add_argument("--html", default=None, help="also write a self-contained HTML report here")

    u = sub.add_parser("ui", help="open the local browser interface")
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    ns = ap.parse_args(argv)
    if ns.cmd == "ui":
        from .ui import serve
        serve(ns.port, open_browser=not ns.no_browser)
        return 0
    df = _load(ns.table)
    if ns.drop:
        df = df.drop(columns=[c for c in ns.drop.split(",") if c in df.columns])

    derived = {}
    if ns.derived:
        key, _, cols = ns.derived.partition("=")
        derived[key.strip()] = [c.strip() for c in cols.split(",") if c.strip()]

    study = Study(
        df=df,
        outcome=ns.outcome,
        claimed=[c.strip() for c in ns.claimed.split(",")],
        rival=[c.strip() for c in ns.rival.split(",")] if ns.rival else [],
        group=ns.unit,
        identity=[c.strip() for c in ns.identity.split(",")] if ns.identity else [],
        derived_from=derived,
        kind=ns.kind,
        claim=ns.claim or f"{ns.claimed} explains {ns.outcome}",
    )
    results = audit(study)
    print(render(study, results))
    if ns.json:
        Path(ns.json).write_text(to_json(study, results), encoding="utf-8")
        print(f"\nfull report -> {ns.json}")
    if ns.html:
        from .html import to_html
        Path(ns.html).write_text(to_html(study, results), encoding="utf-8")
        print(f"html report -> {ns.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
