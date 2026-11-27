"""Benchmark: does the control battery independently find the control that
actually killed each claim?

Ground truth comes from cases/corpus.json -- claims the user tested by hand,
pre-registered, over several days. For each case we hand the engine ONLY the
table and the claim, never the answer, and ask which controls it fires.

A case is SCORED as:
  hit        -- the engine's killing control is in the same family as the
                killer control recorded in the corpus
  partial    -- the engine killed or dented the claim, but via a different family
  miss       -- the engine let the claim through
  false_kill -- the corpus says the claim SURVIVED and the engine killed it
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NULLIUS_DATA", ROOT / "cases" / "data"))   # source tables are not redistributed
SRC = Path(os.environ.get("NULLIUS_SOURCE_TABLES", DATA / "source"))
REPORTS = Path(__file__).resolve().parent / "reports"

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullius.core import Study                      # noqa: E402
from nullius.report import audit, render, verdict_of, to_json  # noqa: E402

RES = SRC


# --------------------------------------------------------------------------- #
# Case builders. Each returns a Study built from the SAME tables the original
# analysis used -- no hints about what went wrong.
# --------------------------------------------------------------------------- #

def case_prodomino_crossprotein() -> Study:
    df = pd.read_csv(RES / "compare_merged.csv")
    df = df.drop(columns=[c for c in ["best_score", "n_domains", "res0"] if c in df.columns])
    return Study(
        df=df, outcome="y", claimed=["prodomino"], group="protein",
        claim="ProDomino scores predict whether a domain can be inserted at a site.",
    )


def case_conservation() -> Study:
    df = pd.read_csv(RES / "baselines_sites.csv")
    df = df.drop(columns=[c for c in ["best_score", "n_domains", "res0"] if c in df.columns])
    return Study(
        df=df, outcome="y", claimed=["entropy"], group="protein",
        claim="Sequence conservation (entropy) predicts insertion tolerance.",
    )


def case_binning_offset() -> Study:
    df = pd.read_csv(RES / "gate11_positions.csv")
    df = df.drop(columns=[c for c in ["struct_pos", "phi_prev", "phi_next",
                                      "ss_prev", "helix_middle"] if c in df.columns])
    return Study(
        df=df, outcome="delta", claimed=["A"], group="domain",
        derived_from={"delta": ["A", "G"]},
        claim="The Ala-minus-Gly insertion offset declines as the measured Ala cost rises.",
    )


def case_prodomino_vs_plddt() -> Study:
    """Gate 10: ProDomino against a free structural number, on 401 independent domains."""
    pro = pd.read_csv(RES / "prodomino_tsub.csv").rename(columns={"name": "domain"})
    feat = pd.read_csv(RES / "tsub_features.csv")
    ind = pd.read_csv(RES / "tsuboyama_indels.csv")
    ins = ind[ind.kind == "ins"].groupby(["domain", "pos"], as_index=False)["dG"].mean()
    df = (ins.merge(feat, on=["domain", "pos"], how="inner")
             .merge(pro[["domain", "pos", "prodomino"]], on=["domain", "pos"], how="inner"))
    df = df.drop(columns=[c for c in ["struct_pos", "offset", "aa"] if c in df.columns])
    return Study(
        df=df, outcome="dG", claimed=["prodomino"], group="domain",
        claim="ProDomino scores predict insertion tolerance on unseen natural domains.",
    )


def case_deletion_vs_insertion() -> Study:
    """NEGATIVE CONTROL. The corpus says this one survived every control
    (0.303 kcal/mol [0.257, 0.351]). The engine must NOT kill it."""
    ind = pd.read_csv(RES / "tsuboyama_indels.csv")
    ind = ind[ind.kind.isin(["ins", "del"])]
    agg = ind.groupby(["domain", "pos", "kind"], as_index=False)["dG"].mean()
    wide = agg.pivot_table(index=["domain", "pos"], columns="kind", values="dG").dropna()
    wide = wide.reset_index()
    long = pd.concat([
        wide.assign(dG=wide["del"], is_deletion=1),
        wide.assign(dG=wide["ins"], is_deletion=0),
    ], ignore_index=True)[["domain", "pos", "dG", "is_deletion"]]
    feat = pd.read_csv(RES / "tsub_features.csv")[
        ["domain", "pos", "plddt", "rsa", "is_loop", "dist_term", "length"]]
    long = long.merge(feat, on=["domain", "pos"], how="left")
    return Study(
        df=long, outcome="dG", claimed=["is_deletion"], group="domain",
        kind="contrast",
        claim="A deletion costs more than an insertion at the same position.",
    )


def case_gate11_structure() -> Study:
    """NEGATIVE CONTROL. Corpus verdict: survived (helix minus loop 0.326
    [0.295, 0.358]) using the CORRECTED DSSP labels."""
    pos = pd.read_csv(RES / "gate11_positions.csv")[["domain", "pos", "A", "G", "delta", "rsa"]]
    ss = pd.read_csv(RES / "tsub_ss.csv")[["domain", "struct_pos", "ss"]].assign(
        domain=lambda d: d.domain.str.replace(".pdb", "", regex=False)).rename(
        columns={"struct_pos": "pos", "ss": "ss_dssp"})
    df = pos.merge(ss, on=["domain", "pos"], how="inner").dropna(subset=["delta"])
    df["is_helix"] = (df.ss_dssp == "H").astype(int)
    df = df.drop(columns=["ss_dssp", "A", "G"])
    return Study(
        df=df, outcome="delta", claimed=["is_helix"], group="domain",
        kind="contrast",
        claim="Ala is preferred over Gly for insertion in helices more than in loops.",
    )


def case_tissue_label_channel() -> Study:
    """Second lab (live-cell imaging). Corpus: refuted by a label-channel
    negative control, RR 0.75 (0.69-0.82)."""
    D = DATA
    comp = pd.read_csv(D / "tissue_competition.csv").rename(columns={"type": "minority_label"})
    ctrl = pd.read_csv(D / "tissue_control_wtwt.csv").rename(columns={"type": "minority_label"})
    comp, ctrl = comp.drop(columns=["y_apo"]), ctrl.drop(columns=["y_apo"])
    return Study(
        df=comp, outcome="y_div", claimed=["minority_label"], rival=["density", "t"],
        group="field", kind="contrast", stratify="density", negative_control=ctrl,
        claim="Loser cells divide at a different rate than wild-type cells at matched density.",
    )


CASES = {
    "tissue-loser-own-division": (case_tissue_label_channel, "measurement_artifact"),
    "insertion-prodomino-pooled": (case_prodomino_crossprotein, "unit_of_analysis"),
    "insertion-conservation-contradiction": (case_conservation, "unit_of_analysis"),
    "insertion-binning-trap": (case_binning_offset, "selection_on_outcome"),
    "insertion-prodomino-vs-plddt": (case_prodomino_vs_plddt, "baseline_sufficiency"),
    # negative controls: the engine must let these through
    "indel-deletion-vs-insertion": (case_deletion_vs_insertion, None),
    "insertion-gate11-dssp": (case_gate11_structure, None),
}


def main(verbose: bool = False) -> None:
    corpus = {c["id"]: c for c in json.load(open(ROOT / "cases" / "corpus.json"))}
    out = []

    for cid, (builder, expected_family) in CASES.items():
        truth = corpus.get(cid, {})
        study = builder()
        results = audit(study)
        (REPORTS / ('dev_' + cid + '.json')).write_text(to_json(study, results), encoding='utf-8')
        if verbose:
            print(render(study, results))

        killers = [r for r in results if r.applied and r.verdict == "refuted"]
        dents = [r for r in results if r.applied and r.verdict == "shrank"]
        # The corpus records "shrank" as well as "refuted". A control that DENTS a
        # claim the corpus says was dented is a hit, not a near miss -- scoring only
        # outright kills would reward an engine tuned to cry wolf.
        fams = {r.family for r in killers + dents}
        truth_verdict = truth.get("final_verdict", "?")

        if expected_family is None or truth_verdict == "survived":
            outcome = "false_kill" if killers else "hit"
        elif expected_family in fams:
            # and the strength must match: a corpus "refuted" needs a kill
            if truth_verdict == "refuted" and not killers:
                outcome = "partial"
            else:
                outcome = "hit"
        elif killers or dents:
            outcome = "partial"
        else:
            outcome = "miss"

        out.append({
            "case": cid,
            "rows": len(study.df),
            "units": study.n_groups(),
            "corpus_verdict": truth_verdict,
            "corpus_killer": truth.get("killer_control"),
            "expected_family": expected_family,
            "engine_verdict": verdict_of(results),
            "engine_killers": [f"{r.name}" for r in killers],
            "outcome": outcome,
        })

    print("=" * 110)
    print("NULLIUS BENCHMARK -- does the engine find the control that actually killed each claim?")
    print("=" * 110)
    for r in out:
        print(f"\n{r['case']}   ({r['rows']:,} rows, {r['units']} units)")
        print(f"   corpus:  {r['corpus_verdict']:12s} killed by  {r['corpus_killer']}")
        print(f"            expected family: {r['expected_family']}")
        print(f"   engine:  {r['engine_verdict']:22s} fired: {', '.join(r['engine_killers']) or '(nothing)'}")
        print(f"   ->       {r['outcome'].upper()}")

    tally = pd.Series([r["outcome"] for r in out]).value_counts().to_dict()
    print("\n" + "=" * 110)
    print("TALLY:", tally, f"   ({tally.get('hit', 0)}/{len(out)} hit)")
    print("=" * 110)

    json.dump(out, open(REPORTS / "benchmark_results.json", "w"), indent=2)


if __name__ == "__main__":
    main(verbose="-v" in sys.argv)
