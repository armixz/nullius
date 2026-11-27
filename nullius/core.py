"""Core types for Nullius.

The substrate: almost every quantitative claim in the ground-truth corpus reduces to
a *grouped tabular claim* -- rows carrying an outcome, some features, and one or more
grouping / identity columns. Once a claim is in that form, the controls stop being
conceptual advice and become executable operations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


# --------------------------------------------------------------------------- #
# Study: a claim expressed over a table
# --------------------------------------------------------------------------- #

@dataclass
class Study:
    """One claim, in a form controls can act on."""

    df: pd.DataFrame
    outcome: str
    claimed: List[str]
    """The feature(s) the claim is ABOUT -- what the author says carries the signal."""

    rival: List[str] = field(default_factory=list)
    """Cheap/obvious features a sceptic would try instead. Empty = use every other numeric column."""

    group: Optional[str] = None
    """Unit of analysis: protein, domain, field of view, cell line, patient. The thing
    that should have been the unit but usually is not."""

    identity: List[str] = field(default_factory=list)
    """Columns whose values must not span a train/test split (homolog, plate, subject)."""

    task: str = "auto"          # "classification" | "regression" | "auto"

    kind: str = "prediction"
    """"prediction" -- the claim is that this feature/model is useful, so a cheap rival
    that matches it refutes it.
    "contrast" -- the claim is that A differs from B at matched positions. A rival
    feature predicting the outcome better is NOT a refutation of a contrast; only the
    contrast's own controls (pairing, permutation, placebo) can kill it."""

    claim: str = ""
    derived_from: Dict[str, List[str]] = field(default_factory=dict)
    """outcome (or any column) -> the measured columns it was computed from.
    e.g. {"delta": ["A", "G"]}. This is what makes selection-on-outcome detectable."""

    higher_is_better: bool = True

    negative_control: Optional[pd.DataFrame] = None
    """A table with the SAME columns where the claimed exposure exists as a label but
    cannot matter biologically (e.g. labelled vs unlabelled cells of one genotype).
    Any effect found there belongs to the measurement, not the biology."""

    stratify: Optional[str] = None
    """Covariate to match on when comparing exposed vs reference (e.g. local density)."""

    # -- derived ----------------------------------------------------------- #

    def __post_init__(self) -> None:
        if self.task == "auto":
            y = self.df[self.outcome].dropna()
            uniq = y.unique()
            self.task = "classification" if len(uniq) <= 2 else "regression"
        if not self.rival:
            skip = set(self.claimed) | {self.outcome, self.group} | set(self.identity)
            skip |= {c for cols in self.derived_from.values() for c in cols}
            self.rival = [
                c for c in self.df.columns
                if c not in skip and pd.api.types.is_numeric_dtype(self.df[c])
            ]

    def units_usable(self) -> bool:
        """v2: per-unit analysis is only meaningful if scorable units hold most of the
        rows. With hundreds of 1-3 row units (genes in ClinVar) it is not, and the
        unit-level controls must stand down instead of scoring the scraps."""
        if not self.group:
            return False
        if getattr(self, "_units_usable", None) is None:
            d = self.df.dropna(subset=[self.outcome])
            ok_rows, n_ok = 0, 0
            for _, sub in d.groupby(self.group, observed=True):
                y = sub[self.outcome].to_numpy(dtype=float)
                good = len(y) >= MIN_UNIT_ROWS
                if good and self.task == "classification":
                    pos = float((y > 0).sum())
                    good = min(pos, len(y) - pos) >= MIN_CLASS_ROWS
                if good:
                    ok_rows += len(y)
                    n_ok += 1
            self._units_usable = bool(n_ok >= 3 and ok_rows >= 0.5 * len(d))
        return self._units_usable

    @property
    def groups(self) -> Optional[pd.Series]:
        return self.df[self.group] if self.group else None

    def n_groups(self) -> int:
        return int(self.df[self.group].nunique()) if self.group else 0

    def clean(self, cols: Sequence[str]) -> pd.DataFrame:
        keep = [c for c in cols if c in self.df.columns]
        sub = self.df[list(dict.fromkeys([*keep, self.outcome] + ([self.group] if self.group else [])))]
        return sub.dropna(subset=[self.outcome])


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

MIN_UNIT_ROWS = 10
MIN_CLASS_ROWS = 3
"""v2: a unit needs this many rows (and this many of each class) before a score inside
it means anything. v1 scored 8-row units and reported AUROC 1.000 from one benign row."""


def score(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> float:
    """One number, comparable across controls. AUROC for binary, Spearman for continuous."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < MIN_UNIT_ROWS:
        return float("nan")
    if task == "classification":
        if len(np.unique(y_true)) < 2:
            return float("nan")
        pos = float((y_true > 0).sum())
        if min(pos, len(y_true) - pos) < MIN_CLASS_ROWS:
            return float("nan")
        return float(roc_auc_score(y_true, y_pred))
    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        return float("nan")
    return float(stats.spearmanr(y_true, y_pred).statistic)


def chance(task: str) -> float:
    return 0.5 if task == "classification" else 0.0


def _model(task: str, kind: str):
    if kind == "linear":
        if task == "classification":
            return make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(max_iter=2000),
            )
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
    if task == "classification":
        return HistGradientBoostingClassifier(max_iter=200, random_state=0)
    return HistGradientBoostingRegressor(max_iter=200, random_state=0)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: List[str],
                outcome: str, task: str, kind: str = "linear") -> np.ndarray:
    feats = [f for f in feats if f in train.columns]
    if not feats:
        return np.zeros(len(test))
    Xtr, ytr = train[feats].to_numpy(dtype=float), train[outcome].to_numpy(dtype=float)
    Xte = test[feats].to_numpy(dtype=float)
    ok = np.isfinite(ytr)
    Xtr, ytr = Xtr[ok], ytr[ok]
    if len(ytr) < 10 or (task == "classification" and len(np.unique(ytr)) < 2):
        return np.full(len(test), np.nan)
    m = _model(task, kind)
    if kind != "linear":  # HGB handles NaN natively; imputer path is in the pipeline
        Xtr = np.nan_to_num(Xtr, nan=np.nanmedian(Xtr) if np.isfinite(Xtr).any() else 0.0)
        Xte = np.nan_to_num(Xte, nan=np.nanmedian(Xtr) if np.isfinite(Xtr).any() else 0.0)
    m.fit(Xtr, ytr)
    if task == "classification" and hasattr(m, "predict_proba"):
        return m.predict_proba(Xte)[:, 1]
    return m.predict(Xte)


MAX_LOGO_GROUPS = 20
"""Above this many units, hold out BLOCKS of units instead of one at a time.
Leave-one-out over hundreds of units costs hundreds of fits and buys nothing."""


def group_folds(study: Study, df: pd.DataFrame, n_folds: int = 5):
    """Yield (fold_label, test_mask). One unit per fold while units are few,
    blocks of units once they are many."""
    vals = df[study.group]
    uniq = pd.unique(vals)
    if len(uniq) <= MAX_LOGO_GROUPS:
        for g in uniq:
            yield str(g), (vals == g).to_numpy()
        return
    rng = np.random.default_rng(0)
    order = np.array(uniq, dtype=object)
    rng.shuffle(order)
    blocks = np.array_split(order, min(n_folds, len(order)))
    for i, blk in enumerate(blocks):
        yield f"fold{i+1} ({len(blk)} units)", vals.isin(list(blk)).to_numpy()


def leave_one_group_out(study: Study, feats: List[str], kind: str = "linear"):
    """Yield (fold_label, y_true, y_pred) for each held-out block of units."""
    if not study.group:
        return
    df = study.clean(feats + study.rival + study.claimed).reset_index(drop=True)
    for label, mask in group_folds(study, df):
        test, train = df[mask], df[~mask]
        if len(train) < 20 or len(test) < 8:
            continue
        pred = fit_predict(train, test, feats, study.outcome, study.task, kind)
        yield label, test[study.outcome].to_numpy(dtype=float), pred


# --------------------------------------------------------------------------- #
# Fast permutation statistic
# --------------------------------------------------------------------------- #

def rank_machine(x: np.ndarray, y: np.ndarray, unit_idx, task: str):
    """Return f(y_values) -> statistic, built so a permutation costs a dot product.

    Spearman on ranks is Pearson on ranks; AUROC on a binary outcome is a linear
    function of the ranks of x among the positives. Precomputing the ranks of x per
    unit turns 500 permutations from 500*n_units scipy calls into array arithmetic.
    """
    blocks = []
    for idx in (unit_idx if unit_idx is not None else [np.arange(len(x))]):
        xi, yi = x[idx], y[idx]
        ok = np.isfinite(xi) & np.isfinite(yi)
        idx = np.asarray(idx)[ok]
        if len(idx) < MIN_UNIT_ROWS:
            continue
        if task == "classification":
            npos_ = float((y[idx] > 0).sum())
            if min(npos_, len(idx) - npos_) < MIN_CLASS_ROWS:
                continue
        rx = stats.rankdata(x[idx])
        if task == "classification":
            blocks.append(("auc", idx, rx))
        else:
            rxc = rx - rx.mean()
            nrm = np.linalg.norm(rxc)
            if nrm == 0:
                continue
            blocks.append(("rho", idx, rxc / nrm))
    if not blocks:
        return None

    def stat(yv: np.ndarray) -> float:
        out = []
        for kind_, idx, rx in blocks:
            yi = yv[idx]
            if kind_ == "auc":
                npos = float(yi.sum()); nneg = float(len(yi) - npos)
                if npos == 0 or nneg == 0:
                    continue
                out.append((rx[yi > 0].sum() - npos * (npos + 1) / 2) / (npos * nneg))
            else:
                ry = stats.rankdata(yi)
                ryc = ry - ry.mean()
                nrm = np.linalg.norm(ryc)
                if nrm == 0:
                    continue
                out.append(float(rx @ (ryc / nrm)))
        return float(np.mean(out)) if out else float("nan")

    return stat


# --------------------------------------------------------------------------- #
# Control results
# --------------------------------------------------------------------------- #

@dataclass
class ControlResult:
    name: str
    family: str
    applied: bool
    verdict: str          # "survived" | "shrank" | "refuted" | "not_applicable" | "inconclusive"
    headline: str
    before: Optional[float] = None
    after: Optional[float] = None
    detail: Dict[str, Any] = field(default_factory=dict)
    why: str = ""

    @property
    def damage(self) -> float:
        if self.before is None or self.after is None:
            return 0.0
        if not (np.isfinite(self.before) and np.isfinite(self.after)):
            return 0.0
        return float(self.before - self.after)


class Control:
    """A check the original analysis probably did not run."""

    name: str = "control"
    family: str = "other"
    question: str = ""

    def applies(self, study: Study) -> tuple[bool, str]:
        return True, ""

    def run(self, study: Study) -> ControlResult:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, study: Study) -> ControlResult:
        ok, why_not = self.applies(study)
        if not ok:
            return ControlResult(self.name, self.family, False, "not_applicable",
                                 f"not applicable: {why_not}")
        try:
            return self.run(study)
        except Exception as exc:  # a control that crashes must not kill the battery
            return ControlResult(self.name, self.family, False, "inconclusive",
                                 f"control failed to run: {type(exc).__name__}: {exc}")
