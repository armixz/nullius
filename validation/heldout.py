"""Held-out evaluation. See PREREG_heldout.md. Run once on the frozen engine."""
import json, sys, hashlib
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NULLIUS_DATA", ROOT / "cases" / "data"))   # source tables are not redistributed
SRC = Path(os.environ.get("NULLIUS_SOURCE_TABLES", DATA / "source"))
REPORTS = Path(__file__).resolve().parent / "reports"
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullius.core import Study
from nullius.report import audit, render, verdict_of, to_json
D = DATA

def h1():
    df = pd.read_csv(D / "state_zeroshot_genes.csv").drop(columns=["line"])
    return Study(df=df, outcome="real_delta", claimed=["state_delta"],
                 rival=["crossline_delta", "mean_delta"], group="unit",
                 claim="Arc State predicts the expression change of a knock-down in an unseen cell line.")
def h2():
    df = pd.read_csv(D / "pdz_calls.csv")
    return Study(df=df, outcome="is_interaction", claimed=["binding_intensity"],
                 rival=["n_replicates", "peptide_uM"], group="pdz",
                 claim="A PDZ-peptide pair is called an interaction on the basis of a measured, statistical detection decision.")
def h3():
    df = pd.read_csv(D / "gate3_three_proteins.csv")
    return Study(df=df, outcome="score", claimed=["prodomino"], group="protein",
                 claim="ProDomino predicts insertion tolerance in TEM-1, DHFR and Kir2.1.")
def h4():
    g = pd.read_csv(D / "state_zeroshot_genes.csv")
    rows = []
    for u, s in g.groupby("unit"):
        rows.append({"line": s.line.iloc[0],
                     "accuracy": np.corrcoef(s.state_delta, s.real_delta)[0, 1],
                     "S1_agreement_with_lookup": np.corrcoef(s.state_delta, s.crossline_delta)[0, 1],
                     "S2_predicted_effect_size": float(np.linalg.norm(s.state_delta))})
    return Study(df=pd.DataFrame(rows), outcome="accuracy", claimed=["S1_agreement_with_lookup"],
                 rival=["S2_predicted_effect_size"], group="line",
                 claim="Agreement with a cross-line lookup is a trust signal that ranks the model's accuracy.")
def h5():
    keep = ["field", "t", "density", "n_nb", "y_div", "has_minority_neighbour"]
    c = pd.read_csv(D / "tissue_nb_competition.csv"); k = pd.read_csv(D / "tissue_nb_control.csv")
    for d in (c, k): d["has_minority_neighbour"] = (d.n_min >= 1).astype(int)
    return Study(df=c[keep], outcome="y_div", claimed=["has_minority_neighbour"], rival=["density", "t", "n_nb"],
                 group="field", kind="contrast", stratify="density", negative_control=k[keep],
                 claim="Wild-type cells with a loser neighbour divide more than those without, at matched density.")

CASES = [("H1 state-zeroshot", h1, "refuted", "baseline_sufficiency"),
         ("H2 pdz-calls", h2, "refuted", "measurement_artifact"),
         ("H3 gate3", h3, "refuted", "baseline_sufficiency"),
         ("H4 trust-signal", h4, "shrank", "baseline_sufficiency"),
         ("H5 loser-neighbour (negative)", h5, "survived", None)]
out = []
for name, build, truth, fam in CASES:
    study = build(); res = audit(study)
    print(render(study, res)); print()
    kills = [r for r in res if r.applied and r.verdict == "refuted"]
    dents = [r for r in res if r.applied and r.verdict == "shrank"]
    fams = {r.family for r in kills + dents}
    if fam is None: o = "false_kill" if kills else "hit"
    elif fam in fams: o = "partial" if (truth == "refuted" and fam not in {r.family for r in kills}) else "hit"
    elif kills or dents: o = "partial"
    else: o = "miss"
    out.append({"case": name, "truth": truth, "expected_family": fam, "engine": verdict_of(res),
                "kills": [r.name for r in kills], "dents": [r.name for r in dents], "outcome": o})
    (REPORTS / ("heldout_" + name.split()[0] + ".json")).write_text(to_json(study, res), encoding="utf-8")
print("=" * 100)
for r in out: print(f"{r['case']:32s} truth {r['truth']:9s} engine {r['engine']:22s} kills {r['kills']} dents {r['dents']} -> {r['outcome'].upper()}")
json.dump(out, open(REPORTS / "heldout_results.json", "w"), indent=2)
