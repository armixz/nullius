"""A self-contained HTML report: one file, no network, opens anywhere.

Layout: the verdict first and large, then the controls that killed or dented the claim
with their numbers before and after, then everything else that ran.
"""

from __future__ import annotations

from html import escape
from typing import List

import numpy as np

from .core import ControlResult, Study
from .report import verdict_of

CSS = """
:root{--bg:#fff;--ink:#101418;--mute:#4a5460;--rule:#d5dae0;--soft:#f3f5f7;
--kill:#9c1c14;--kill-bg:#fde9e7;--kill-ink:#3a1f1c;
--dent:#8a4b00;--dent-bg:#fdf1dc;--dent-ink:#3d2a0a;
--held:#11603f;--held-bg:#e3f4ec;--held-ink:#0f2f22;--on:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#101418;--ink:#eef1f4;--mute:#a7b0ba;--rule:#2b333c;--soft:#1a2027;
--kill:#ff8f85;--kill-bg:#2b1614;--kill-ink:#f6d9d5;
--dent:#f0b45a;--dent-bg:#2a2011;--dent-ink:#f4e3c4;
--held:#6fd3a5;--held-bg:#11261d;--held-ink:#d3efe2;--on:#101418}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Inter,system-ui,-apple-system,"Segoe UI",sans-serif}
.w{max-width:70rem;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.top{padding-block:1.1rem;font-weight:700;font-size:1.3rem;letter-spacing:-.02em}
.band{background:var(--vb)}.band .w{padding-block:2.6rem 2.9rem;display:flex;flex-direction:column;gap:.9rem}
.meta{font-size:.88rem;font-weight:500;color:var(--vi);overflow-wrap:anywhere}
.claim{font-size:1.2rem;color:var(--vi);margin:0}
.big{font-weight:700;font-size:clamp(2.8rem,9vw,5.2rem);line-height:.95;letter-spacing:-.04em;color:var(--vc);margin:0}
.lead{font-size:clamp(1.05rem,2.4vw,1.35rem);max-width:34em;color:var(--vi);margin:0}
main.w{padding-block:2.4rem 3.5rem;display:flex;flex-direction:column;gap:2.4rem}
h2{font-size:1.55rem;letter-spacing:-.02em;margin:0 0 .9rem}
.hit{border:1px solid var(--rule);border-radius:16px;padding:1.3rem;margin-bottom:1rem;display:flex;flex-direction:column;gap:.9rem}
.hit h3{margin:0;font-size:1.15rem}.hit p{margin:0;color:var(--mute);overflow-wrap:anywhere}
.tag{font-weight:600;font-size:.9rem}.k{color:var(--kill)}.d{color:var(--dent)}.h{color:var(--held)}.n{color:var(--mute)}
.nums{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:.8rem}
.num{background:var(--soft);border-radius:14px;padding:1rem 1.1rem;display:flex;flex-direction:column;gap:.2rem}
.num.after{background:var(--c);color:var(--on)}
.num span{font-size:.85rem}.num b{font-size:2.3rem;letter-spacing:-.03em;line-height:1.05;font-variant-numeric:tabular-nums}
.bars{font-size:.85rem;display:flex;flex-direction:column;gap:.3rem}
.brow{display:grid;grid-template-columns:minmax(0,17rem) minmax(3rem,1fr) 3.4rem;gap:.6rem;align-items:center}
.lab{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.trk{height:.8rem;background:var(--soft);border-radius:4px;overflow:hidden}
.fill{display:block;height:100%;background:var(--rule)}.claimed .fill{background:var(--ink)}
.val{text-align:right;font-variant-numeric:tabular-nums}
.row{display:flex;flex-wrap:wrap;gap:.5rem 1.2rem;align-items:baseline;padding:1rem 0;border-top:1px solid var(--rule)}
.row:last-child{border-bottom:1px solid var(--rule)}
.row .tag{flex:0 0 6rem}.row .nm{flex:1 1 13rem;min-width:0;font-weight:600}.row .tx{flex:3 1 22rem;min-width:0;color:var(--mute);overflow-wrap:anywhere}
.why{font-size:.9rem}
footer{color:var(--mute);font-size:.92rem;max-width:44em}
"""

FRIENDLY = {
    "baseline_sufficiency": "Cheap rival",
    "pooled_vs_within": "Pooled vs within",
    "group_heterogeneity": "Disagreement between units",
    "unit_identity_baseline": "Unit identity alone",
    "selection_on_outcome": "Outcome regressed on its own component",
    "outcome_is_threshold": "Outcome is a cutoff",
    "negative_control_cohort": "Negative-control cohort",
    "label_circularity": "Label is a binned column",
    "composition_confound": "Mix of classes inside units",
    "label_permutation": "Shuffled labels",
    "dynamic_range": "Outcome resolution",
    "identity_leakage": "Repeated entities",
}
PLAIN = {
    "baseline_sufficiency": "Something cheaper does at least as well.",
    "pooled_vs_within": "It holds inside each {unit} and breaks once they are pooled.",
    "group_heterogeneity": "It does not hold in every {unit}: some point the opposite way.",
    "unit_identity_baseline": "Knowing which {unit} a row came from predicts the outcome just as well.",
    "selection_on_outcome": "The outcome is being compared with one of the measurements it is made of.",
    "outcome_is_threshold": "The outcome is a cutoff on one of the columns, not an independent measurement.",
    "negative_control_cohort": "The same difference appears where only the label differs.",
    "label_circularity": "A label in the table is a binned copy of another column.",
    "composition_confound": "Most units contain only one of the classes being compared.",
    "label_permutation": "The effect is no larger than shuffled labels produce.",
    "dynamic_range": "The outcome cannot express what is claimed.",
    "identity_leakage": "The same entity appears on both sides of a split.",
}
TAG = {"refuted": ("k", "Killed"), "shrank": ("d", "Dented"), "survived": ("h", "Held"),
       "inconclusive": ("n", "Unclear")}
BAND = {"REFUTED": ("kill", "Refuted."), "SURVIVES, DIMINISHED": ("dent", "Survives, diminished."),
        "SURVIVES": ("held", "Survives."), "NOT TESTABLE AS STATED": ("dent", "Not testable as stated.")}


def _num(v) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.3f}".replace("-", "−")


def _sentence(text: str) -> str:
    text = text.strip().replace(" -- ", ": ").replace("+/-", "±")
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


def to_html(study: Study, results: List[ControlResult], questions: dict | None = None) -> str:
    verdict = verdict_of(results)
    tone, word = BAND.get(verdict, ("dent", verdict.title() + "."))
    ran = [r for r in results if r.applied]
    hits = [r for r in ran if r.verdict in ("refuted", "shrank")]
    rest = [r for r in ran if r.verdict not in ("refuted", "shrank")]
    skipped = [r for r in results if not r.applied]
    unit_word = study.group or "unit"
    if hits:
        lead = PLAIN.get(hits[0].name, _sentence(hits[0].headline)).format(unit=unit_word)
        if verdict != "REFUTED":
            lead = "It holds, with a caveat. " + lead
    else:
        lead = "No control that applies to this table could break it."

    p = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
         '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">',
         f"<title>Nullius audit</title><style>{CSS}</style></head><body>",
         '<div class="w top">Nullius</div>',
         f'<div class="band" style="--vb:var(--{tone}-bg);--vc:var(--{tone});--vi:var(--{tone}-ink)"><div class="w">',
         '<div class="meta">' + escape(
             f"{len(study.df):,} rows"
             + (f" · {study.n_groups()} units of {study.group}" if study.group else "")
             + f" · outcome {study.outcome} · claimed {', '.join(study.claimed)}") + "</div>",
         f'<p class="claim">“{escape(study.claim)}”</p>',
         f'<p class="big">{escape(word)}</p><p class="lead">{escape(lead)}</p></div></div>',
         '<main class="w">']

    if hits:
        p.append("<section><h2>What broke it</h2>" if verdict == "REFUTED" else "<section><h2>What dented it</h2>")
        for r in hits:
            cls, tag = TAG[r.verdict]
            color = "var(--kill)" if r.verdict == "refuted" else "var(--dent)"
            p.append(f'<div class="hit"><div><span class="tag {cls}">{tag}</span></div>'
                     f"<h3>{escape(FRIENDLY.get(r.name, r.name))}</h3><p>{escape(_sentence(r.headline))}</p>")
            if _num(r.before) and _num(r.after):
                p.append(f'<div class="nums"><div class="num"><span>Before</span><b>{_num(r.before)}</b></div>'
                         f'<div class="num after" style="--c:{color}"><span>After</span><b>{_num(r.after)}</b></div></div>')
            table = (r.detail or {}).get("table")
            if table:
                mx = max(abs(t["mean"]) for t in table) or 1.0
                p.append('<div class="bars">')
                for t in table[:8]:
                    cl = "brow claimed" if t["model"].startswith("CLAIMED") else "brow"
                    p.append(f'<div class="{cl}"><span class="lab">{escape(t["model"])}</span>'
                             f'<span class="trk"><span class="fill" style="width:{100 * abs(t["mean"]) / mx:.1f}%"></span></span>'
                             f'<span class="val">{_num(t["mean"])}</span></div>')
                p.append("</div>")
            if r.why:
                p.append(f'<p class="why">{escape(r.why)}</p>')
            p.append("</div>")
        p.append("</section>")

    if rest:
        p.append("<section><h2>" + ("Everything else that ran" if hits else "What ran") + "</h2>")
        for r in rest:
            cls, tag = TAG.get(r.verdict, ("n", "Unclear"))
            p.append(f'<div class="row"><span class="tag {cls}">{tag}</span>'
                     f'<span class="nm">{escape(FRIENDLY.get(r.name, r.name))}</span>'
                     f'<span class="tx">{escape(_sentence(r.headline))}</span></div>')
        p.append("</section>")

    foot = "A kill is a lead to check, not a finding. Read the numbers behind each control before believing it."
    if skipped:
        foot += f" {len(skipped)} controls did not apply to this table: " + ", ".join(
            FRIENDLY.get(r.name, r.name).lower() for r in skipped) + "."
    p.append(f"<footer>{escape(foot)}</footer></main></body></html>")
    return "".join(p)
