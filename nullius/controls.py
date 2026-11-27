"""The control battery.

Each control answers one question the original analysis probably did not ask.
They are deliberately boring: the corpus says the destructive ones almost always are.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .core import (
    rank_machine,
    Control, ControlResult, Study, chance, fit_predict, leave_one_group_out, score,
)


# --------------------------------------------------------------------------- #
# 1. Baseline sufficiency -- in the corpus this killed 8 of 21 claims and
#    changed the verdict every single time it was run.
# --------------------------------------------------------------------------- #

class BaselineSufficiency(Control):
    name = "baseline_sufficiency"
    family = "baseline_sufficiency"
    question = "Does something cheap and obvious do just as well?"

    def applies(self, study: Study):
        if not study.rival:
            return False, "no rival features to try"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        task = study.task
        rows = []

        c0 = chance(task)

        def evaluate(label: str, feats: List[str], raw: str | None = None):
            if raw:
                # A single feature needs no fitting: score it inside every unit and
                # average. Direction is taken from the overall mean (a sceptic may flip
                # a feature's sign once, not separately per unit).
                df = study.clean([raw]).dropna(subset=[raw])
                if study.units_usable():
                    per = [score(sub[study.outcome].to_numpy(dtype=float),
                                 sub[raw].to_numpy(dtype=float), task)
                           for _, sub in df.groupby(study.group, observed=True)]
                else:
                    per = [score(df[study.outcome].to_numpy(dtype=float),
                                 df[raw].to_numpy(dtype=float), task)]
                per = np.array([v for v in per if np.isfinite(v)])
                if not len(per):
                    return
                sign = 1.0 if per.mean() >= c0 else -1.0
                oriented = c0 + sign * (per - c0)
                rows.append({"model": label, "mean": float(oriented.mean()),
                             "worst": float(oriented.min()), "n_groups": int(len(per))})
                return
            if study.group and study.n_groups() >= 3:
                per = []
                for g, yt, yp in leave_one_group_out(study, feats):
                    s = score(yt, yp, task)
                    if np.isfinite(s):
                        per.append(s)
                if not per:
                    return
                rows.append({"model": label, "mean": float(np.mean(per)),
                             "worst": float(np.min(per)), "n_groups": len(per)})
            else:
                df = study.clean(feats)
                n = len(df)
                idx = np.arange(n)
                rng = np.random.default_rng(0)
                rng.shuffle(idx)
                yp = np.full(n, np.nan)
                for f in np.array_split(idx, 5):
                    mask = np.zeros(n, bool); mask[f] = True
                    yp[f] = fit_predict(df[~mask], df[mask], feats, study.outcome, task)
                s = score(df[study.outcome].to_numpy(dtype=float), yp, task)
                if np.isfinite(s):
                    rows.append({"model": label, "mean": s, "worst": s, "n_groups": 1})

        # Apples to apples: a single feature is scored raw on both sides, so the
        # comparison cannot be decided by a fitted coefficient's sign.
        evaluate(f"CLAIMED ({'+'.join(study.claimed)})", study.claimed,
                 raw=study.claimed[0] if len(study.claimed) == 1 else None)
        if len(study.claimed) == 1:
            evaluate(f"CLAIMED ({study.claimed[0]}), fitted across units", study.claimed)
        for r in study.rival:
            evaluate(f"rival: {r} alone", [r], raw=r)
        if len(study.rival) > 1:
            evaluate("rival: all cheap features", study.rival)

        if not rows:
            return ControlResult(self.name, self.family, False, "inconclusive",
                                 "could not evaluate any model")

        tab = pd.DataFrame(rows)
        claimed = tab[tab.model.str.startswith("CLAIMED")].iloc[0]
        rivals = tab[~tab.model.str.startswith("CLAIMED")]
        if rivals.empty:
            return ControlResult(self.name, self.family, False, "inconclusive", "no rivals evaluated")
        best = rivals.loc[rivals["mean"].idxmax()]

        gap = float(claimed["mean"] - best["mean"])
        if gap <= 0 and study.kind == "contrast":
            # A contrast claim ("A differs from B at matched positions") is not refuted
            # by some other variable predicting the outcome better. Report, do not kill.
            verdict = "survived"
            head = (f"{best['model']} predicts the outcome better "
                    f"({best['mean']:.3f} vs {claimed['mean']:.3f}), but the claim is a "
                    f"paired contrast, so this is context, not a refutation")
        elif gap < -0.02:
            verdict = "refuted"
            head = (f"{best['model']} BEATS the claim "
                    f"({best['mean']:.3f} vs {claimed['mean']:.3f})")
        elif gap <= 0:
            # A lead of under 0.02 either way is a tie, and a tie is a dent, not a kill.
            verdict = "shrank"
            head = (f"{best['model']} does as well as the claim "
                    f"({best['mean']:.3f} vs {claimed['mean']:.3f})")
        elif gap < 0.02:
            verdict = "shrank"
            head = (f"the claim leads {best['model']} by only {gap:.3f} "
                    f"({claimed['mean']:.3f} vs {best['mean']:.3f})")
        else:
            verdict = "survived"
            head = (f"the claim leads the best cheap rival by {gap:.3f} "
                    f"({claimed['mean']:.3f} vs {best['mean']:.3f})")

        return ControlResult(
            self.name, self.family, True, verdict, head,
            before=float(claimed["mean"]), after=float(best["mean"]),
            detail={"table": tab.sort_values("mean", ascending=False).to_dict("records")},
            why=("A claim earns its complexity only against the cheapest thing that could "
                 "work. Evaluated leave-one-group-out where a grouping exists."),
        )


# --------------------------------------------------------------------------- #
# 2. Pooled vs within -- scores that rank correctly inside each unit but are not
#    comparable across units. This is the ProDomino failure (0.495 pooled).
# --------------------------------------------------------------------------- #

class PooledVsWithin(Control):
    name = "pooled_vs_within"
    family = "unit_of_analysis"
    question = "Does the score survive being used the way a customer would use it -- pooled across units?"

    def applies(self, study: Study):
        if not study.group:
            return False, "no grouping column declared"
        if study.n_groups() < 3:
            return False, f"only {study.n_groups()} groups"
        if not study.units_usable():
            return False, "units too small to score individually (v2 guard)"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        out = []
        for feat in study.claimed:
            df = study.clean([feat]).dropna(subset=[feat])
            pooled = score(df[study.outcome], df[feat], study.task)
            within = []
            offsets = {}
            for g, sub in df.groupby(study.group, observed=True):
                s = score(sub[study.outcome], sub[feat], study.task)
                if np.isfinite(s):
                    within.append(s)
                    offsets[str(g)] = {"score": s,
                                       "mean_feature": float(sub[feat].mean()),
                                       "base_rate": float(sub[study.outcome].mean()),
                                       "n": int(len(sub))}
            if not within:
                continue
            out.append({"feature": feat, "pooled": pooled,
                        "within_mean": float(np.mean(within)),
                        "within_min": float(np.min(within)),
                        "per_group": offsets})

        if not out:
            return ControlResult(self.name, self.family, False, "inconclusive",
                                 "no claimed feature could be scored")

        worst = min(out, key=lambda r: r["pooled"] - chance(study.task))
        drop = worst["within_mean"] - worst["pooled"]
        c = chance(study.task)

        # is the per-group mean feature value anti-correlated with the base rate?
        pg = worst["per_group"]
        mf = [v["mean_feature"] for v in pg.values()]
        br = [v["base_rate"] for v in pg.values()]
        offset_r = float(stats.spearmanr(mf, br).statistic) if len(mf) >= 3 else float("nan")

        if worst["pooled"] < c - 0.05 and worst["within_mean"] > c + 0.05:
            verdict = "refuted"
            head = (f"'{worst['feature']}' ranks within units ({worst['within_mean']:.3f}) but REVERSES "
                    f"when pooled ({worst['pooled']:.3f}) -- its scores are not comparable across units")
        elif worst["pooled"] <= c + 0.02 and worst["within_mean"] > c + 0.05:
            verdict = "refuted"
            head = (f"'{worst['feature']}' ranks within units ({worst['within_mean']:.3f}) but is at "
                    f"CHANCE pooled ({worst['pooled']:.3f}) -- its scores are not comparable across units")
        elif drop > 0.05:
            verdict = "shrank"
            head = (f"'{worst['feature']}' loses {drop:.3f} when pooled "
                    f"({worst['within_mean']:.3f} within -> {worst['pooled']:.3f} pooled)")
        else:
            verdict = "survived"
            head = (f"'{worst['feature']}' holds up pooled ({worst['pooled']:.3f} vs "
                    f"{worst['within_mean']:.3f} within)")

        return ControlResult(
            self.name, self.family, True, verdict, head,
            before=worst["within_mean"], after=worst["pooled"],
            detail={"features": out, "offset_vs_baserate_spearman": offset_r},
            why=("A per-unit ranking is not a usable score. If each unit sits at its own "
                 "offset, pooling destroys the ranking -- and pooling is how the score gets used."),
        )


# --------------------------------------------------------------------------- #
# 3. Group heterogeneity -- one number hides opposite effects.
# --------------------------------------------------------------------------- #

class GroupHeterogeneity(Control):
    name = "group_heterogeneity"
    family = "unit_of_analysis"
    question = "Does the effect keep its direction in every unit, or is the headline an average over disagreement?"

    def applies(self, study: Study):
        if not study.group:
            return False, "no grouping column declared"
        if study.n_groups() < 3:
            return False, f"only {study.n_groups()} groups"
        if not study.units_usable():
            return False, "units too small to score individually (v2 guard)"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        c = chance(study.task)
        rows = []
        for feat in study.claimed + study.rival:
            df = study.clean([feat]).dropna(subset=[feat]).reset_index(drop=True)
            idx_by_unit = [i for i in df.groupby(study.group, observed=True).indices.values()
                           if len(i) >= 8]
            if len(idx_by_unit) < 3:
                continue
            x = df[feat].to_numpy(dtype=float)
            y = df[study.outcome].to_numpy(dtype=float)
            per_unit = [rank_machine(x, y, [i], study.task) for i in idx_by_unit]
            obs = np.array([f(y) for f in per_unit if f is not None])
            obs = obs[np.isfinite(obs)]
            if len(obs) < 3:
                continue

            # How much spread does SAMPLING NOISE alone produce? With ~50 rows per
            # unit, per-unit estimates scatter widely even when the true effect is
            # identical everywhere. Comparing spread against zero cries wolf; compare
            # it against the spread a within-unit permutation produces.
            rng = np.random.default_rng(0)
            null_sd = []
            for _ in range(60):
                perm = y.copy()
                for i in idx_by_unit:
                    sl = perm[i]; rng.shuffle(sl); perm[i] = sl
                v = np.array([f(perm) for f in per_unit if f is not None])
                v = v[np.isfinite(v)]
                if len(v) >= 3:
                    null_sd.append(v.std())
            null_sd = float(np.mean(null_sd)) if null_sd else float("nan")
            obs_sd = float(obs.std())
            excess = (max(0.0, obs_sd ** 2 - null_sd ** 2) / obs_sd ** 2
                      if obs_sd > 0 and np.isfinite(null_sd) else float("nan"))

            rows.append({
                "feature": feat, "mean": float(obs.mean()),
                "min": float(obs.min()), "max": float(obs.max()),
                "spread": float(obs.max() - obs.min()),
                "sd_across_units": obs_sd, "sd_expected_from_noise": null_sd,
                "share_of_variance_that_is_real": excess,
                # v2: "wrong side" is relative to the feature's own overall direction.
                # A predictor that is consistently NEGATIVE in every unit agrees with itself.
                "units_below_chance": int(((1.0 if obs.mean() >= c else -1.0) * (obs - c) < 0).sum()),
                "n_units": int(len(obs)),
            })

        if not rows:
            return ControlResult(self.name, self.family, False, "inconclusive", "nothing scorable")

        claimed_rows = [r for r in rows if r["feature"] in study.claimed]
        focus = max(claimed_rows or rows,
                    key=lambda r: (r["share_of_variance_that_is_real"]
                                   if np.isfinite(r["share_of_variance_that_is_real"]) else 0))
        exc = focus["share_of_variance_that_is_real"]
        below = focus["units_below_chance"] / max(focus["n_units"], 1)

        # Real disagreement needs BOTH: more spread than noise explains, AND units
        # that genuinely land on the wrong side.
        #
        # But heterogeneity refutes a claim of UNIVERSALITY, not a claim about an
        # average. "This predictor works, use it on your protein" dies if it fails in
        # some proteins. "Deletions cost 0.30 kcal/mol more than insertions" is an
        # average with a confidence interval and is not touched by units differing.
        if study.kind == "contrast" and np.isfinite(exc) and exc > 0.5:
            verdict = "shrank"
            head = (f"'{focus['feature']}' really does vary across units "
                    f"({focus['min']:.3f} to {focus['max']:.3f}, {exc*100:.0f}% beyond noise) -- "
                    f"the average is still an average, but it is not a universal rule")
        elif np.isfinite(exc) and exc > 0.5 and below > 0.15:
            verdict = "refuted"
            head = (f"'{focus['feature']}' genuinely disagrees across units: "
                    f"{exc*100:.0f}% of the between-unit variance is real (not noise) and "
                    f"{focus['units_below_chance']}/{focus['n_units']} units point the opposite way "
                    f"to the overall effect")
        elif np.isfinite(exc) and exc > 0.5:
            verdict = "shrank"
            head = (f"'{focus['feature']}' varies really across units "
                    f"({focus['min']:.3f} to {focus['max']:.3f}; {exc*100:.0f}% of the "
                    f"variance exceeds sampling noise)")
        else:
            verdict = "survived"
            head = (f"'{focus['feature']}' varies across units no more than sampling noise "
                    f"explains (sd {focus['sd_across_units']:.3f} vs "
                    f"{focus['sd_expected_from_noise']:.3f} expected)")

        return ControlResult(
            self.name, self.family, True, verdict, head,
            before=focus["sd_across_units"], after=focus["sd_expected_from_noise"],
            detail={"features": rows},
            why=("A pooled number is a weighted average. But per-unit estimates scatter from "
                 "noise alone, so heterogeneity counts only above what permutation produces."),
        )


# --------------------------------------------------------------------------- #
# 4. Selection on outcome -- conditioning on a variable that shares measurement
#    error with the outcome manufactures a slope. The gate11 binning trap.
# --------------------------------------------------------------------------- #

class SelectionOnOutcome(Control):
    name = "selection_on_outcome"
    family = "selection_on_outcome"
    question = "Is the outcome being regressed on one of the measurements it is made of?"

    def applies(self, study: Study):
        comps = study.derived_from.get(study.outcome, [])
        if not comps:
            return False, "outcome not declared as derived from measured columns"
        shared = [c for c in comps if c in study.claimed + study.rival]
        if not shared:
            return False, "no claimed/rival feature shares a component with the outcome"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        comps = study.derived_from[study.outcome]
        shared = [c for c in comps if c in study.claimed + study.rival]
        others = [c for c in comps if c not in shared]
        rng = np.random.default_rng(0)
        findings = []

        for s_col in shared:
            df = study.df.dropna(subset=[study.outcome, s_col] + others).copy()
            if len(df) < 50:
                continue
            obs = float(stats.linregress(df[s_col], df[study.outcome]).slope)

            # Null that PRESERVES the shared component: break any real relation by
            # shuffling the *other* component, then rebuild the outcome.
            null = []
            if others:
                for _ in range(200):
                    perm = df[others[0]].to_numpy(dtype=float).copy()
                    if study.group:
                        for _, idx in df.groupby(study.group, observed=True).indices.items():
                            sl = perm[idx]; rng.shuffle(sl); perm[idx] = sl
                    else:
                        rng.shuffle(perm)
                    y_null = df[s_col].to_numpy(dtype=float) - perm
                    null.append(stats.linregress(df[s_col], y_null).slope)
            null = np.array(null) if null else np.array([np.nan])

            # The honest estimator: instrument with an independent measurement of the
            # same row, if the study declares one.
            indep = [c for c in study.rival if c not in comps]
            instrumented = None
            if indep:
                iv = indep[0]
                try:
                    a = stats.linregress(df[iv], df[study.outcome]).slope
                    b = stats.linregress(df[iv], df[s_col]).slope
                    if abs(b) > 1e-9:
                        instrumented = float(a / b)
                except Exception:
                    instrumented = None

            findings.append({
                "conditioning_variable": s_col,
                "observed_slope": obs,
                "null_slope_mean": float(np.nanmean(null)),
                "null_slope_sd": float(np.nanstd(null)),
                "share_of_slope_that_is_artefact": (
                    float(np.nanmean(null) / obs) if abs(obs) > 1e-12 else float("nan")),
                "instrumented_slope": instrumented,
            })

        if not findings:
            return ControlResult(self.name, self.family, False, "inconclusive",
                                 "not enough complete rows")

        worst = max(findings, key=lambda f: abs(f.get("share_of_slope_that_is_artefact") or 0))
        shareval = worst["share_of_slope_that_is_artefact"]

        if np.isfinite(shareval) and abs(shareval) > 0.3:
            verdict = "refuted"
            head = (f"regressing on '{worst['conditioning_variable']}' is contaminated: the observed "
                    f"slope is {worst['observed_slope']:.3f}, but a null with no real relation "
                    f"already gives {worst['null_slope_mean']:.3f}")
        else:
            verdict = "survived"
            head = (f"conditioning on '{worst['conditioning_variable']}' induces little artefact "
                    f"(null slope {worst['null_slope_mean']:.3f} vs observed {worst['observed_slope']:.3f})")

        return ControlResult(
            self.name, self.family, True, verdict, head,
            before=worst["observed_slope"],
            after=(worst["instrumented_slope"] if worst["instrumented_slope"] is not None
                   else worst["observed_slope"] - worst["null_slope_mean"]),
            detail={"findings": findings, "outcome_components": comps},
            why=("The outcome is a difference of measurements. Binning or regressing it on one "
                 "of those same measurements makes regression to the mean look like a real decline."),
        )


# --------------------------------------------------------------------------- #
# 5. Composition confound -- a within-unit claim that is secretly between-unit.
# --------------------------------------------------------------------------- #

class CompositionConfound(Control):
    name = "composition_confound"
    family = "composition_confound"
    question = "Are the units pure enough in the comparison class that a 'within' claim is really 'between'?"

    def applies(self, study: Study):
        if not study.group:
            return False, "no grouping column declared"
        cats = self._cats(study)
        if not cats:
            return False, "no categorical class column to compare across"
        return True, ""

    @staticmethod
    def _cats(study: Study) -> List[str]:
        skip = {study.outcome, study.group, *study.identity, *study.claimed}
        out = []
        for c in study.df.columns:
            if c in skip:
                continue
            if pd.api.types.is_numeric_dtype(study.df[c]):
                continue
            if 2 <= study.df[c].nunique(dropna=True) <= 8:
                out.append(c)
        return out

    def run(self, study: Study) -> ControlResult:
        rows = []
        for cat in self._cats(study):
            df = study.df.dropna(subset=[cat, study.group, study.outcome])
            purity = []
            for _, sub in df.groupby(study.group, observed=True):
                if len(sub) < 5:
                    continue
                frac = sub[cat].value_counts(normalize=True).max()
                purity.append(frac)
            if len(purity) < 3:
                continue
            purity = np.array(purity)
            # Every PAIR of classes, not just the two commonest: the claim may be about
            # a pair that is rare overall but is exactly the comparison being made.
            # (Loops co-occur with everything; helix-vs-strand is the pair that bites.)
            classes = [c for c, n in df[cat].value_counts().items() if n >= 20]
            counts = {g: sub[cat].value_counts()
                      for g, sub in df.groupby(study.group, observed=True)
                      if len(sub) >= 5}
            pairs = []
            for i, a in enumerate(classes):
                for b in classes[i + 1:]:
                    mixed = sum(1 for vc in counts.values()
                                if vc.get(a, 0) >= 3 and vc.get(b, 0) >= 3)
                    pairs.append({"pair": [str(a), str(b)], "units_with_both": int(mixed),
                                  "frac": float(mixed / max(len(counts), 1))})
            if not pairs:
                continue
            worst_pair = min(pairs, key=lambda p: p["frac"])
            rows.append({
                "class_column": cat, "n_units": int(len(counts)),
                "median_purity": float(np.median(purity)),
                "units_dominated_by_one_class(>=80%)": int((purity >= 0.8).sum()),
                "worst_pair": worst_pair["pair"],
                "units_with_both_commonest_classes": worst_pair["units_with_both"],
                "commonest_classes": worst_pair["pair"],
                "all_pairs": sorted(pairs, key=lambda p: p["frac"]),
            })

        if not rows:
            return ControlResult(self.name, self.family, False, "inconclusive",
                                 "no class column with enough units")

        worst = min(rows, key=lambda r: r["units_with_both_commonest_classes"] / max(r["n_units"], 1))
        frac_mixed = worst["units_with_both_commonest_classes"] / max(worst["n_units"], 1)

        if frac_mixed < 0.35:
            verdict = "refuted"
            head = (f"only {worst['units_with_both_commonest_classes']} of {worst['n_units']} units "
                    f"contain both '{worst['commonest_classes'][0]}' and '{worst['commonest_classes'][1]}' "
                    f"-- a within-unit comparison on '{worst['class_column']}' is mostly between-unit")
        elif frac_mixed < 0.6:
            verdict = "shrank"
            head = (f"{frac_mixed*100:.0f}% of units contain both classes of "
                    f"'{worst['class_column']}'; the comparison is partly between-unit")
        else:
            verdict = "survived"
            head = (f"{frac_mixed*100:.0f}% of units contain both classes of "
                    f"'{worst['class_column']}' -- a within-unit comparison is well supported")

        return ControlResult(
            self.name, self.family, True, verdict, head,
            before=1.0, after=float(frac_mixed),
            detail={"class_columns": rows},
            why=("If units are nearly pure in the class being compared, a class mean pooled "
                 "over units is a between-unit comparison wearing a within-unit label."),
        )


# --------------------------------------------------------------------------- #
# 6. Label permutation -- the null the analysis never drew.
# --------------------------------------------------------------------------- #

class LabelPermutation(Control):
    name = "label_permutation"
    family = "permutation"
    question = "How big does this effect look when the labels carry no information?"

    def run(self, study: Study) -> ControlResult:
        feat = study.claimed[0]
        df = study.clean([feat]).dropna(subset=[feat])
        if len(df) < 30:
            return ControlResult(self.name, self.family, False, "inconclusive", "too few rows")
        df = df.reset_index(drop=True)
        x = df[feat].to_numpy(dtype=float)
        y = df[study.outcome].to_numpy(dtype=float)
        idx_by_unit = (list(df.groupby(study.group, observed=True).indices.values())
                       if study.units_usable() else None)

        # Scored the SAME way the labels are permuted: within unit, then averaged.
        # Pooling here would compare against a null that unit offsets have biased.
        statistic = rank_machine(x, y, idx_by_unit, study.task)
        if statistic is None:
            return ControlResult(self.name, self.family, False, "inconclusive",
                                 "no unit had enough complete rows")

        obs = statistic(y)
        n_perm = 500 if len(df) < 5_000 else 200
        rng = np.random.default_rng(0)
        units = idx_by_unit if idx_by_unit is not None else [np.arange(len(y))]
        null = []
        for _ in range(n_perm):
            perm = y.copy()
            for idx in units:            # permute WITHIN units: keeps unit structure
                sl = perm[idx]; rng.shuffle(sl); perm[idx] = sl
            s = statistic(perm)
            if np.isfinite(s):
                null.append(s)
        null = np.array(null)
        if len(null) < 50:
            return ControlResult(self.name, self.family, False, "inconclusive", "null did not build")
        p = float((np.abs(null - chance(study.task)) >= abs(obs - chance(study.task))).mean())
        verdict = "survived" if p < 0.05 else "refuted"
        head = (f"'{feat}' scores {obs:.3f}; within-unit permutation null "
                f"{null.mean():.3f} +/- {null.std():.3f}, empirical p = {p:.3f}")
        return ControlResult(
            self.name, self.family, True, verdict, head,
            before=obs, after=float(null.mean()),
            detail={"p_value": p, "null_mean": float(null.mean()), "null_sd": float(null.std()),
                    "n_permutations": int(len(null))},
            why="Permuting within units preserves unit structure, so the null keeps the confounds.",
        )


# --------------------------------------------------------------------------- #
# 7. Dynamic range -- can the outcome even express the claim?
# --------------------------------------------------------------------------- #

class DynamicRange(Control):
    name = "dynamic_range"
    family = "dynamic_range"
    question = "Does the outcome have the resolution to show what is claimed?"

    def run(self, study: Study) -> ControlResult:
        y = study.df[study.outcome].dropna()
        n = len(y)
        info: Dict[str, object] = {"n": int(n)}
        problems = []

        if study.task == "classification":
            rate = float(y.mean())
            info["positive_rate"] = rate
            info["n_positive"] = int(y.sum())
            if min(rate, 1 - rate) * n < 30:
                problems.append(f"only {int(min(rate, 1-rate)*n)} rows in the minority class")
            if study.group:
                degenerate = []
                for g, sub in study.df.groupby(study.group, observed=True):
                    yy = sub[study.outcome].dropna()
                    if len(yy) and yy.nunique() < 2:
                        degenerate.append(str(g))
                info["units_with_one_class_only"] = degenerate
                if degenerate:
                    info["note"] = f"{len(degenerate)} unit(s) contain only one class"
        else:
            ties = float(y.duplicated().mean())
            info["tie_fraction"] = ties
            info["iqr"] = float(y.quantile(0.75) - y.quantile(0.25))
            info["range"] = [float(y.min()), float(y.max())]
            info["distinct_values"] = int(y.nunique())
            if y.nunique() < 10:     # rounding alone (many duplicates) does not hurt a rank statistic
                problems.append(f"the outcome takes only {y.nunique()} distinct values")
            if info["iqr"] == 0:
                problems.append("interquartile range is zero")

        # censoring / piling at a bound
        vc = y.value_counts()
        if len(vc) and vc.iloc[0] / n > 0.2 and study.task != "classification":
            problems.append(f"{vc.iloc[0]/n*100:.0f}% of rows sit at the single value {vc.index[0]!r} "
                            f"(censoring or a hand-picked floor?)")
            info["modal_value"] = float(vc.index[0])
            info["modal_share"] = float(vc.iloc[0] / n)

        # v2: only an outcome that truly cannot vary is a refutation. Ties and pile-ups
        # are a caution about the measurement, not proof the claim is false.
        fatal = [p_ for p_ in problems if "minority class" in p_ or "interquartile range is zero" in p_]
        verdict = "refuted" if fatal else ("shrank" if problems else "survived")
        head = ("; ".join(problems) if problems
                else f"outcome has usable resolution over {n} rows")
        return ControlResult(self.name, self.family, True, verdict, head,
                             detail=info,
                             why="An assay that cannot express the outcome produces confident nulls.")


# --------------------------------------------------------------------------- #
# 8. Identity leakage -- the same thing on both sides of the split.
# --------------------------------------------------------------------------- #

class IdentityLeakage(Control):
    name = "identity_leakage"
    family = "leakage"
    question = "Would a random split put the same entity in train and test?"

    def applies(self, study: Study):
        if not study.identity:
            return False, "no identity columns declared"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        rows = []
        for col in study.identity:
            vc = study.df[col].value_counts()
            repeated = int((vc > 1).sum())
            rows.append({
                "identity_column": col, "n_unique": int(len(vc)),
                "values_appearing_more_than_once": repeated,
                "max_rows_for_one_value": int(vc.iloc[0]) if len(vc) else 0,
                "share_of_rows_in_repeated_values": float(vc[vc > 1].sum() / len(study.df)),
            })
        worst = max(rows, key=lambda r: r["share_of_rows_in_repeated_values"])
        sh = worst["share_of_rows_in_repeated_values"]
        if sh > 0.2:
            verdict = "refuted"
            head = (f"{sh*100:.0f}% of rows share a '{worst['identity_column']}' value with another row "
                    f"-- a random split leaks; split by this column instead")
        else:
            verdict = "survived"
            head = f"'{worst['identity_column']}' is nearly unique per row ({sh*100:.0f}% repeated)"
        return ControlResult(self.name, self.family, True, verdict, head,
                             before=1.0, after=float(1 - sh), detail={"identity_columns": rows},
                             why="Repeated entities across a split inflate every held-out number.")


# --------------------------------------------------------------------------- #
# 9. Label circularity -- a categorical covariate that is merely a binned copy of
#    a continuous one already in the table carries no independent evidence.
#    (How a wrong secondary-structure assignment hides: it was DEFINED by the
#    dihedral boxes it is then "validated" against.)
# --------------------------------------------------------------------------- #

class LabelCircularity(Control):
    name = "label_circularity"
    family = "measurement_artifact"
    question = "Is a categorical label just a binned version of a column already here?"

    def applies(self, study: Study):
        if not self._cats(study):
            return False, "no categorical column to check"
        nums = self._nums(study)
        if not nums:
            return False, "no numeric column to check against"
        return True, ""

    @staticmethod
    def _cats(study: Study) -> List[str]:
        skip = {study.outcome, study.group, *study.identity}
        return [c for c in study.df.columns
                if c not in skip and not pd.api.types.is_numeric_dtype(study.df[c])
                and 2 <= study.df[c].nunique(dropna=True) <= 8]

    @staticmethod
    def _nums(study: Study) -> List[str]:
        skip = {study.outcome, study.group, *study.identity}
        return [c for c in study.df.columns
                if c not in skip and pd.api.types.is_numeric_dtype(study.df[c])]

    def run(self, study: Study) -> ControlResult:
        from sklearn.model_selection import cross_val_score
        from sklearn.tree import DecisionTreeClassifier

        rows = []
        for cat in self._cats(study):
            for num in self._nums(study):
                sub = study.df[[cat, num]].dropna()
                if len(sub) < 200 or sub[cat].nunique() < 2:
                    continue
                X = sub[[num]].to_numpy(dtype=float)
                y = sub[cat].astype(str).to_numpy()
                base = float(pd.Series(y).value_counts(normalize=True).max())
                try:
                    acc = float(cross_val_score(
                        DecisionTreeClassifier(max_depth=4, random_state=0),
                        X, y, cv=3, scoring="accuracy").mean())
                except Exception:
                    continue
                rows.append({"label": cat, "predicted_from": num,
                             "accuracy": acc, "majority_baseline": base,
                             "excess_over_majority": acc - base})

        if not rows:
            return ControlResult(self.name, self.family, False, "inconclusive",
                                 "not enough complete rows")

        worst = max(rows, key=lambda r: r["accuracy"])
        if worst["accuracy"] > 0.95:
            verdict = "refuted"
            head = (f"'{worst['label']}' is reconstructed from '{worst['predicted_from']}' alone at "
                    f"{worst['accuracy']*100:.1f}% accuracy -- it is a binned copy of that column, "
                    f"not independent evidence")
        elif worst["accuracy"] > 0.85 and worst["excess_over_majority"] > 0.3:
            verdict = "shrank"
            head = (f"'{worst['label']}' is largely determined by '{worst['predicted_from']}' "
                    f"({worst['accuracy']*100:.1f}% vs {worst['majority_baseline']*100:.1f}% majority)")
        else:
            verdict = "survived"
            head = (f"no categorical label is reducible to a single numeric column "
                    f"(best: '{worst['label']}' from '{worst['predicted_from']}' at "
                    f"{worst['accuracy']*100:.1f}%)")

        return ControlResult(
            self.name, self.family, True, verdict, head,
            before=1.0, after=float(1 - worst["accuracy"]),
            detail={"checks": sorted(rows, key=lambda r: -r["accuracy"])[:12]},
            why=("A class comparison is only informative if the classes were assigned by "
                 "something other than the variable you are comparing them with."),
        )


# --------------------------------------------------------------------------- #
# 10. Negative-control cohort -- run the identical contrast where the exposure is
#     only a label. In the corpus this exposed a 25% imaging artefact that every
#     labelled-vs-unlabelled comparison in a public dataset inherits.
# --------------------------------------------------------------------------- #

def _mh_ratio(df: pd.DataFrame, exposure: str, outcome: str, stratify: Optional[str]) -> float:
    """Mantel-Haenszel risk ratio (binary outcome) of exposed vs reference,
    stratified by deciles of one covariate."""
    e = df[exposure].to_numpy(dtype=float) > 0
    y = df[outcome].to_numpy(dtype=float)
    if stratify:
        v = df[stratify].to_numpy(dtype=float)
        edges = np.quantile(v, np.linspace(0, 1, 11))
        strat = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, 9)
    else:
        strat = np.zeros(len(df), dtype=int)
    num = den = 0.0
    for s_ in np.unique(strat):
        m = strat == s_
        n = m.sum()
        if n:
            num += y[m & e].sum() * (m & ~e).sum() / n
            den += y[m & ~e].sum() * (m & e).sum() / n
    return float(num / den) if den > 0 else float("nan")


def _mh_boot(df, exposure, outcome, stratify, unit, reps=400, seed=0):
    rng = np.random.default_rng(seed)
    if unit and df[unit].nunique() >= 3:
        by = {u: g for u, g in df.groupby(unit, observed=True)}
        keys = list(by)
        vals = []
        for _ in range(reps):
            pick = rng.choice(len(keys), len(keys))
            vals.append(_mh_ratio(pd.concat([by[keys[i]] for i in pick]), exposure, outcome, stratify))
    else:
        n = len(df)
        vals = [_mh_ratio(df.iloc[rng.integers(0, n, n)], exposure, outcome, stratify)
                for _ in range(reps)]
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


class NegativeControlCohort(Control):
    name = "negative_control_cohort"
    family = "measurement_artifact"
    question = "Does the same contrast appear where the exposure is only a label?"

    def applies(self, study: Study):
        if study.negative_control is None:
            return False, "no negative-control table supplied"
        if study.task != "classification":
            return False, "implemented for binary outcomes"
        if len(study.claimed) != 1 or study.df[study.claimed[0]].nunique() != 2:
            return False, "needs one binary exposure"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        ex, out, st, unit = study.claimed[0], study.outcome, study.stratify, study.group
        main = _mh_ratio(study.df, ex, out, st)
        main_ci = _mh_boot(study.df, ex, out, st, unit)
        nc = study.negative_control
        neg = _mh_ratio(nc, ex, out, st)
        neg_ci = _mh_boot(nc, ex, out, st, unit)
        artefact = neg_ci[0] > 1 or neg_ci[1] < 1
        if artefact:
            verdict = "refuted"
            head = (f"the LABEL ALONE shifts the outcome: risk ratio {neg:.2f} "
                    f"(95% {neg_ci[0]:.2f}-{neg_ci[1]:.2f}) in a cohort where exposed and reference "
                    f"are biologically identical; the main contrast ({main:.2f}, "
                    f"{main_ci[0]:.2f}-{main_ci[1]:.2f}) cannot be read at face value")
        else:
            verdict = "survived"
            head = (f"negative-control cohort shows no label effect (risk ratio {neg:.2f}, "
                    f"95% {neg_ci[0]:.2f}-{neg_ci[1]:.2f}); main contrast {main:.2f} "
                    f"({main_ci[0]:.2f}-{main_ci[1]:.2f})")
        return ControlResult(
            self.name, self.family, True, verdict, head, before=main, after=neg,
            detail={"main_rr": main, "main_ci95": main_ci, "negative_control_rr": neg,
                    "negative_control_ci95": neg_ci, "stratified_by": st,
                    "n_main": int(len(study.df)), "n_negative_control": int(len(nc))},
            why=("If two groups differ only by a label and still differ in the outcome, the "
                 "instrument is measuring the label."),
        )


# --------------------------------------------------------------------------- #
# v2 controls, added after the blind external round. Post hoc.
# --------------------------------------------------------------------------- #

class OutcomeIsThreshold(Control):
    name = "outcome_is_threshold"
    family = "measurement_artifact"
    question = "Is the binary outcome just a cutoff on one of the columns?"

    def applies(self, study: Study):
        if study.task != "classification":
            return False, "binary outcomes only"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        from sklearn.metrics import roc_auc_score
        hits = []
        for f in study.claimed + study.rival:
            d = study.df[[f, study.outcome]].dropna()
            if len(d) < 50 or d[study.outcome].nunique() < 2:
                continue
            a = roc_auc_score(d[study.outcome], d[f])
            if a >= 0.9995 or a <= 0.0005:
                hi = d.loc[d[study.outcome] > 0, f]
                lo = d.loc[d[study.outcome] <= 0, f]
                if a <= 0.0005:
                    hi, lo = lo, hi
                overlap = int((lo > hi.min()).sum() + (hi < lo.max()).sum())
                hits.append({"feature": f, "auroc": float(a), "n_rows": int(len(d)),
                             "rows_on_wrong_side": overlap,
                             "cut_between": [float(lo.max()), float(hi.min())]})
        if not hits:
            return ControlResult(self.name, self.family, True, "survived",
                                 "no column separates the outcome perfectly")
        h = hits[0]
        head = (f"the outcome is a hard cutoff on '{h['feature']}': {h['n_rows']:,} rows, "
                f"{h['rows_on_wrong_side']} on the wrong side, the line falls between "
                f"{h['cut_between'][0]:.4g} and {h['cut_between'][1]:.4g} -- a threshold someone "
                f"chose, not an independent measurement")
        return ControlResult(self.name, self.family, True, "refuted", head, before=1.0, after=0.0,
                             detail={"perfect_separators": hits},
                             why="A label defined by thresholding a column cannot be evidence about that column.")


class UnitIdentityBaseline(Control):
    name = "unit_identity_baseline"
    family = "leakage"
    question = "Does knowing WHICH unit a row is from predict the outcome as well as the claimed score?"

    def applies(self, study: Study):
        if study.task != "classification" or not study.group:
            return False, "needs a binary outcome and a unit column"
        if study.n_groups() < 20:
            return False, "fewer than 20 units"
        return True, ""

    def run(self, study: Study) -> ControlResult:
        from sklearn.metrics import roc_auc_score
        f = study.claimed[0]
        d = study.df[[f, study.outcome, study.group]].dropna()
        y = d[study.outcome].to_numpy(dtype=float)
        g = d.groupby(study.group, observed=True)[study.outcome]
        n = g.transform("count").to_numpy(dtype=float)
        sm = g.transform("sum").to_numpy(dtype=float)
        glob = (y.sum() - y) / (len(y) - 1)
        loo = np.where(n > 1, (sm - y) / np.maximum(n - 1, 1), glob)   # the row itself is never used
        a_unit = float(roc_auc_score(y, loo))
        a_claim = float(roc_auc_score(y, d[f]))
        a_claim = max(a_claim, 1 - a_claim)
        detail = {"auroc_claimed_score": a_claim, "auroc_unit_identity_only": a_unit,
                  "rows": int(len(d)), "rows_in_units_with_other_rows": int((n > 1).sum())}
        gap = a_claim - a_unit
        if gap <= 0:
            verdict = "refuted"
            head = (f"unit identity alone (the label rate of the OTHER rows in the same "
                    f"'{study.group}') reaches AUROC {a_unit:.3f}; the claimed score reaches {a_claim:.3f}")
        elif gap < 0.05:
            verdict = "shrank"
            head = f"the claimed score ({a_claim:.3f}) barely beats knowing the unit ({a_unit:.3f})"
        else:
            verdict = "survived"
            head = f"the claimed score ({a_claim:.3f}) clearly beats unit identity alone ({a_unit:.3f})"
        return ControlResult(self.name, self.family, True, verdict, head, before=a_claim, after=a_unit,
                             detail=detail,
                             why=("If labels cluster by gene, patient or plate, any score that also "
                                  "clusters there looks predictive without knowing anything about the row."))


BATTERY: List[Control] = [
    OutcomeIsThreshold(),
    UnitIdentityBaseline(),
    NegativeControlCohort(),
    LabelCircularity(),
    BaselineSufficiency(),
    PooledVsWithin(),
    GroupHeterogeneity(),
    SelectionOnOutcome(),
    CompositionConfound(),
    LabelPermutation(),
    DynamicRange(),
    IdentityLeakage(),
]
