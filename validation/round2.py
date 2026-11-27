"""Blind round 2 (see PREREG_round2.md). Engine v2, run once."""
import sys
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NULLIUS_DATA", ROOT / "cases" / "data"))   # source tables are not redistributed
SRC = Path(os.environ.get("NULLIUS_SOURCE_TABLES", DATA / "source"))
REPORTS = Path(__file__).resolve().parent / "reports"

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullius.core import Study                              # noqa: E402
from nullius.report import audit, render, to_json           # noqa: E402

D = DATA
RES = SRC
T = lambda n: pd.read_csv(D / f"topolska_{n}.csv")          # noqa: E731
rng = np.random.default_rng(7)


def subs_table(score_df, score_col):
    """Substitution scores joined to measured ddG and the cheap rivals."""
    ddg = T("esm1b_score_subs")[["pdb_name", "mut", "ddG_ML"]]
    g = T("GEMME_sub_predictions")[["pdb_name", "mut", "Pos", "Score"]].rename(columns={"Score": "gemme"})
    p = T("provean_subs").rename(columns={"score": "provean"})[["pdb_name", "mut", "provean"]]
    r = T("tsuboyama_rsasa").rename(columns={"rSASA": "solvent_exposure"})
    df = (score_df[["pdb_name", "mut", score_col]].merge(ddg, on=["pdb_name", "mut"])
          .merge(g, on=["pdb_name", "mut"]).merge(p, on=["pdb_name", "mut"])
          .merge(r, on=["pdb_name", "Pos"]).drop(columns=["mut", "Pos"]))
    keep = rng.choice(df.pdb_name.unique(), min(120, df.pdb_name.nunique()), replace=False)
    return df[df.pdb_name.isin(keep)]


def r1():
    m = T("model5p_proteingym_ins").rename(columns={"INDEL-E": "indeli_e"})[["domain", "ddG", "indeli_e", "Pos"]]
    return Study(df=m, outcome="ddG", claimed=["indeli_e"], rival=["Pos"], group="domain",
                 claim="INDELi-E predicts the effect of insertions in independent ProteinGym domains.")


def r2():
    e = T("esm1b_score_ins")[["pdb_name", "Pos", "esm1b_score"]]
    ind = pd.read_csv(RES / "tsuboyama_indels.csv")
    ins = (ind[ind.kind == "ins"].groupby(["domain", "pos"], as_index=False)["dG"].mean()
           .rename(columns={"domain": "pdb_name", "pos": "Pos"}))
    f = (pd.read_csv(RES / "tsub_features.csv")[["domain", "pos", "plddt", "rsa", "dist_term"]]
         .rename(columns={"domain": "pdb_name", "pos": "Pos"}))
    df = e.merge(ins, on=["pdb_name", "Pos"]).merge(f, on=["pdb_name", "Pos"]).drop(columns=["Pos"])
    return Study(df=df, outcome="dG", claimed=["esm1b_score"], group="pdb_name",
                 claim="ESM-1b scores predict how well a protein tolerates a single-residue insertion.")


def r3():
    df = subs_table(T("esm1v_predictions"), "avg_esmv1")
    return Study(df=df, outcome="ddG_ML", claimed=["avg_esmv1"], group="pdb_name",
                 claim="The ESM-1v protein language model predicts the stability effect of substitutions.")


def r4():
    d = T("clinvar_ins_final")
    d = d[d.group.isin(["pathogenic", "benign"])]
    df = pd.DataFrame({"gene": d.Gene, "is_pathogenic": (d.group == "pathogenic").astype(int),
                       "indeli_e": d["INDELi-E"], "position_in_protein": d.Pos})
    return Study(df=df, outcome="is_pathogenic", claimed=["indeli_e"], group="gene",
                 claim="INDELi-E scores separate pathogenic from benign ClinVar insertions.")


def r5():
    df = subs_table(T("ddmut_predictions"), "score_ddmut")
    return Study(df=df, outcome="ddG_ML", claimed=["score_ddmut"], group="pdb_name",
                 claim="DDMut, a supervised stability predictor, predicts the stability effect of substitutions.")


for name, b in [("R1 indeli-ins", r1), ("R2 esm1b-ins", r2), ("R3 esm1v-subs", r3),
                ("R4 clinvar-ins", r4), ("R5 ddmut", r5)]:
    s = b()
    res = audit(s)
    print(render(s, res))
    print(flush=True)
    (REPORTS / ("round2_" + name.split()[0] + ".json")).write_text(
        to_json(s, res), encoding="utf-8")
