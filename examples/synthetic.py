"""Three synthetic claims with a known answer. Run:  python examples/synthetic.py

A  a "fancy score" that a cheap feature beats, and whose values sit at a different
   offset in every unit                         -> should be REFUTED
B  a score that really is the best predictor    -> should SURVIVE
C  an outcome that is a difference of two measurements, regressed on one of them
                                                -> should be REFUTED (regression to the mean)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullius import Study, audit, render  # noqa: E402


def case_a(seed: int = 0) -> Study:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(30):
        level = rng.normal(0, 1.5)                      # each unit has its own baseline
        z = rng.normal(size=120)                        # the real signal
        rows.append(pd.DataFrame({
            "unit": f"u{u:02d}",
            "outcome": z + level + rng.normal(0, 0.5, 120),
            "cheap_feature": z + rng.normal(0, 0.6, 120),
            "fancy_score": 0.5 * z + rng.normal(0, 1.0, 120) - 1.2 * level,   # offset runs against the baseline
        }))
    return Study(df=pd.concat(rows, ignore_index=True), outcome="outcome", claimed=["fancy_score"],
                 group="unit", claim="The fancy score predicts the outcome.")


def case_b(seed: int = 1) -> Study:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(30):
        z = rng.normal(size=120)
        rows.append(pd.DataFrame({
            "unit": f"u{u:02d}",
            "outcome": z + rng.normal(0, 0.5, 120),
            "cheap_feature": 0.3 * z + rng.normal(0, 1.0, 120),
            "good_score": z + rng.normal(0, 0.3, 120),
        }))
    return Study(df=pd.concat(rows, ignore_index=True), outcome="outcome", claimed=["good_score"],
                 group="unit", claim="The good score predicts the outcome.")


def case_c(seed: int = 2) -> Study:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(40):
        truth = rng.normal(0, 1, 80)
        a = truth + rng.normal(0, 0.7, 80)              # two noisy measurements of the same thing
        g = truth + rng.normal(0, 0.7, 80)
        rows.append(pd.DataFrame({"unit": f"u{u:02d}", "A": a, "G": g, "delta": a - g}))
    return Study(df=pd.concat(rows, ignore_index=True), outcome="delta", claimed=["A"], group="unit",
                 derived_from={"delta": ["A", "G"]},
                 claim="The A-minus-G offset grows with the measured value of A.")


if __name__ == "__main__":
    for build in (case_a, case_b, case_c):
        study = build()
        print(render(study, audit(study)))
        print()
