"""A self-contained HTML report: one file, no network, opens anywhere."""

from __future__ import annotations

from html import escape
from typing import List

import numpy as np

from .core import ControlResult, Study
from .report import verdict_of

CSS = """
:root{--bg:#f7f6f3;--surface:#fff;--soft:#eceae5;--ink:#16181d;--mute:#5c6069;--rule:#d8d5ce;
--accent:#2f4858;--kill:#a3242b;--dent:#8a5a12;--held:#1f6b55;--bar:#c9c5bc}
@media (prefers-color-scheme:dark){:root{--bg:#111317;--surface:#181b21;--soft:#20242b;--ink:#e8e6e1;
--mute:#9aa0ab;--rule:#2d323b;--accent:#8fb3c7;--kill:#e4737a;--dent:#d9a24a;--held:#5fc2a2;--bar:#39404a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:54rem;margin:0 auto;padding:2rem 16px 4rem}
.mono,.meta,.stamp,.ba,table{font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
h1{font-size:1rem;letter-spacing:.12em;text-transform:uppercase;color:var(--mute);margin:0 0 1rem;font-weight:600}
.claim{font-family:Georgia,"Times New Roman",serif;font-size:1.45rem;line-height:1.3;margin:0 0 .6rem}
.meta{font-size:.78rem;color:var(--mute);overflow-wrap:anywhere}
.verdict{margin:1.2rem 0;padding:.9rem 1rem;background:var(--surface);border:1px solid var(--rule);
border-left:4px solid var(--c);display:flex;gap:1rem;align-items:baseline;flex-wrap:wrap}
.verdict b{font-family:ui-monospace,Menlo,Consolas,monospace;color:var(--c);font-size:1.1rem}
.ctl{background:var(--surface);border:1px solid var(--rule);padding:.8rem 1rem;margin-top:.6rem}
.hd{display:flex;gap:.6rem;align-items:baseline;flex-wrap:wrap}
.stamp{font-size:.66rem;letter-spacing:.08em;text-transform:uppercase;border:1px solid currentColor;padding:.05rem .35rem}
.k{color:var(--kill)}.d{color:var(--dent)}.h{color:var(--held)}.n{color:var(--mute)}
.nm{font-family:ui-monospace,Menlo,Consolas,monospace;font-weight:600;font-size:.86rem}
.fam{font-size:.72rem;color:var(--mute)}.q{font-size:.8rem;color:var(--mute);font-style:italic;margin:.25rem 0}
.hl{margin:.3rem 0;overflow-wrap:anywhere}.ba{font-size:.78rem;color:var(--mute)}
.why{font-size:.8rem;color:var(--mute);margin-top:.3rem}
.bars{margin-top:.5rem;font-size:.74rem;font-family:ui-monospace,Menlo,Consolas,monospace}
.brow{display:grid;grid-template-columns:minmax(0,16rem) minmax(3rem,1fr) 3.4rem;gap:.5rem;align-items:center;margin:.15rem 0}
.lab{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.trk{height:.8rem;background:var(--soft);position:relative}
.fill{position:absolute;top:0;bottom:0;left:0;background:var(--bar)}.claimed .fill{background:var(--accent)}
.val{text-align:right}.skip{font-size:.78rem;color:var(--mute);margin-top:1.2rem}
footer{margin-top:2rem;font-size:.75rem;color:var(--mute);border-top:1px solid var(--rule);padding-top:.8rem}
"""

CLS = {"refuted": "k", "shrank": "d", "survived": "h", "inconclusive": "n", "not_applicable": "n"}
TXT = {"refuted": "killed", "shrank": "dented", "survived": "held", "inconclusive": "?", "not_applicable": "n/a"}


def _num(v) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.3f}"


def to_html(study: Study, results: List[ControlResult], questions: dict | None = None) -> str:
    questions = questions or {}
    verdict = verdict_of(results)
    color = "var(--kill)" if verdict == "REFUTED" else "var(--dent)" if "DIMINISHED" in verdict else "var(--held)"
    ran = [r for r in results if r.applied]
    killed = sum(r.verdict == "refuted" for r in ran)
    dented = sum(r.verdict == "shrank" for r in ran)
    p = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
         '<meta name="viewport" content="width=device-width,initial-scale=1">',
         f"<title>Nullius audit</title><style>{CSS}</style></head><body><div class=\"wrap\">",
         "<h1>Nullius &middot; control audit</h1>",
         f'<p class="claim">&ldquo;{escape(study.claim)}&rdquo;</p>',
         '<div class="meta">' + escape(
             f"{len(study.df):,} rows"
             + (f" · {study.n_groups()} units of {study.group}" if study.group else "")
             + f" · outcome {study.outcome} ({study.task}) · claimed {', '.join(study.claimed)}"
             + (f" · rivals {', '.join(study.rival)}" if study.rival else "")) + "</div>",
         f'<div class="verdict" style="--c:{color}"><b>{escape(verdict)}</b><span>{len(ran)} controls ran: '
         f"{killed} killed it, {dented} dented it, {len(ran) - killed - dented} it survived.</span></div>"]
    for r in ran:
        p.append('<div class="ctl"><div class="hd">'
                 f'<span class="stamp {CLS[r.verdict]}">{TXT[r.verdict]}</span>'
                 f'<span class="nm">{escape(r.name)}</span><span class="fam">{escape(r.family)}</span></div>')
        if questions.get(r.name):
            p.append(f'<div class="q">{escape(questions[r.name])}</div>')
        p.append(f'<div class="hl">{escape(r.headline)}</div>')
        if _num(r.before) and _num(r.after):
            p.append(f'<div class="ba">before {_num(r.before)} &rarr; after {_num(r.after)}</div>')
        table = (r.detail or {}).get("table")
        if table:
            mx = max(abs(t["mean"]) for t in table) or 1.0
            p.append('<div class="bars">')
            for t in table[:8]:
                cls = "brow claimed" if t["model"].startswith("CLAIMED") else "brow"
                p.append(f'<div class="{cls}"><span class="lab">{escape(t["model"])}</span>'
                         f'<span class="trk"><span class="fill" style="width:{100 * abs(t["mean"]) / mx:.1f}%"></span></span>'
                         f'<span class="val">{t["mean"]:.3f}</span></div>')
            p.append("</div>")
        if r.why:
            p.append(f'<div class="why">{escape(r.why)}</div>')
        p.append("</div>")
    skipped = [r for r in results if not r.applied]
    if skipped:
        p.append('<div class="skip">Did not apply: ' + escape("; ".join(
            f"{r.name} ({r.headline.replace('not applicable: ', '')})" for r in skipped)) + "</div>")
    p.append("<footer>A kill is a lead to check, not a finding. Read the numbers behind each control "
             "before believing it.</footer></div></body></html>")
    return "".join(p)
