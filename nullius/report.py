"""Run the battery and render a survival report."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import List

import numpy as np

from .controls import BATTERY
from .core import Control, ControlResult, Study

ORDER = {"refuted": 0, "shrank": 1, "inconclusive": 2, "survived": 3, "not_applicable": 4}
MARK = {"refuted": "KILLED", "shrank": "DENTED", "survived": "held",
        "inconclusive": "  ?  ", "not_applicable": "  -  "}


def audit(study: Study, battery: List[Control] | None = None) -> List[ControlResult]:
    battery = battery if battery is not None else BATTERY
    results = [c(study) for c in battery]
    results.sort(key=lambda r: (ORDER[r.verdict], -abs(r.damage)))
    return results


def verdict_of(results: List[ControlResult]) -> str:
    applied = [r for r in results if r.applied]
    if any(r.verdict == "refuted" for r in applied):
        return "REFUTED"
    if any(r.verdict == "shrank" for r in applied):
        return "SURVIVES, DIMINISHED"
    if not applied:
        return "NOT TESTABLE AS STATED"
    return "SURVIVES"


def render(study: Study, results: List[ControlResult], width: int = 96) -> str:
    L: List[str] = []
    rule = "=" * width
    L.append(rule)
    L.append(f"NULLIUS  |  control audit")
    L.append(rule)
    L.append(f"CLAIM     {study.claim}")
    L.append(f"DATA      {len(study.df):,} rows"
             + (f", {study.n_groups()} units of '{study.group}'" if study.group else ", no unit column")
             + f", outcome '{study.outcome}' ({study.task})")
    L.append(f"CLAIMED   {', '.join(study.claimed)}")
    L.append(f"RIVALS    {', '.join(study.rival) if study.rival else '(none)'}")
    L.append("")

    applied = [r for r in results if r.applied]
    killed = [r for r in applied if r.verdict == "refuted"]
    dented = [r for r in applied if r.verdict == "shrank"]
    L.append(f"VERDICT   {verdict_of(results)}")
    L.append(f"          {len(applied)} controls ran; {len(killed)} killed it, {len(dented)} dented it, "
             f"{len(applied)-len(killed)-len(dented)} it survived")
    L.append("")
    L.append("-" * width)

    for r in results:
        if not r.applied:
            continue
        L.append(f"[{MARK[r.verdict]}]  {r.name}   ({r.family})")
        L.append(f"          {r.headline}")
        if r.before is not None and r.after is not None and np.isfinite(r.before) and np.isfinite(r.after):
            L.append(f"          before {r.before:.4f}  ->  after {r.after:.4f}")
        if r.why:
            L.append(f"          why: {r.why}")
        L.append("")

    skipped = [r for r in results if not r.applied]
    if skipped:
        L.append("-" * width)
        L.append("NOT RUN:")
        for r in skipped:
            L.append(f"  {r.name:26s} {r.headline}")
    L.append(rule)
    return "\n".join(L)


def to_json(study: Study, results: List[ControlResult]) -> str:
    def enc(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    return json.dumps({
        "claim": study.claim,
        "outcome": study.outcome,
        "unit": study.group,
        "n_rows": int(len(study.df)),
        "n_units": study.n_groups(),
        "claimed_features": study.claimed,
        "rival_features": study.rival,
        "verdict": verdict_of(results),
        "controls": [asdict(r) for r in results],
    }, indent=2, default=enc)
