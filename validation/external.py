"""Blind external audits on data deposited with Topolska et al., Nat Commun 2025
(additional_dfs.rds). No ground truth: these were never analysed by us and the engine
(frozen, see PREREG_heldout.md) was not built with them."""
import sys, json
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NULLIUS_DATA", ROOT / "cases" / "data"))   # source tables are not redistributed
SRC = Path(os.environ.get("NULLIUS_SOURCE_TABLES", DATA / "source"))
REPORTS = Path(__file__).resolve().parent / "reports"
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullius.core import Study
from nullius.report import audit, render, to_json, verdict_of
D = DATA
T = lambda n: pd.read_csv(D / f"topolska_{n}.csv")
rng = np.random.default_rng(0)

def x1():
    d = T("clinvar_dels_final"); d = d[d.group.isin(["pathogenic", "benign"])]
    df = pd.DataFrame({"gene": d.Gene, "is_pathogenic": (d.group == "pathogenic").astype(int),
                       "indeli_e": d["INDELi-E"], "position_in_protein": d.Pos})
    return Study(df=df, outcome="is_pathogenic", claimed=["indeli_e"], group="gene",
                 claim="INDELi-E scores separate pathogenic from benign ClinVar deletions.")
def x2():
    e = T("esm1b_score_subs"); g = T("GEMME_sub_predictions")[["pdb_name", "mut", "Pos", "Score"]]
    p = T("provean_subs").rename(columns={"score": "provean"})[["pdb_name", "mut", "provean"]]
    r = T("tsuboyama_rsasa")
    df = e.merge(g, on=["pdb_name", "mut"]).merge(p, on=["pdb_name", "mut"]).merge(r, on=["pdb_name", "Pos"])
    df = df.rename(columns={"Score": "gemme", "rSASA": "solvent_exposure"}).drop(columns=["mut", "Pos"])
    keep = rng.choice(df.pdb_name.unique(), 120, replace=False)
    df = df[df.pdb_name.isin(keep)]
    return Study(df=df, outcome="ddG_ML", claimed=["esm1b_score"], group="pdb_name",
                 claim="The ESM-1b protein language model predicts the stability effect of substitutions.")
def x3():
    e = T("esm1b_score_dels")[["pdb_name", "Pos", "esm1b_score"]]
    ind = pd.read_csv(SRC / "tsuboyama_indels.csv")
    dl = ind[ind.kind == "del"].groupby(["domain", "pos"], as_index=False)["dG"].mean().rename(columns={"domain": "pdb_name", "pos": "Pos"})
    f = pd.read_csv(SRC / "tsub_features.csv")[["domain", "pos", "plddt", "rsa", "dist_term"]].rename(columns={"domain": "pdb_name", "pos": "Pos"})
    df = e.merge(dl, on=["pdb_name", "Pos"]).merge(f, on=["pdb_name", "Pos"]).drop(columns=["Pos"])
    return Study(df=df, outcome="dG", claimed=["esm1b_score"], group="pdb_name",
                 claim="ESM-1b scores predict how well a protein tolerates a single-residue deletion.")
def x4():
    m = T("model5p_proteingym").rename(columns={"INDEL-E": "indeli_e"})[["domain", "ddG", "indeli_e", "Pos"]]
    return Study(df=m, outcome="ddG", claimed=["indeli_e"], rival=["Pos"], group="domain",
                 claim="INDELi-E predicts the effect of deletions in independent ProteinGym domains.")

for name, b in [("X1 clinvar", x1), ("X2 esm1b-subs", x2), ("X3 esm1b-dels", x3), ("X4 indeli-proteingym", x4)]:
    s = b(); res = audit(s)
    print(render(s, res)); print(flush=True)
    (REPORTS / ("external_" + name.split()[0] + ".json")).write_text(to_json(s, res), encoding="utf-8")
