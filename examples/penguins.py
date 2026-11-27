"""Real data, 344 rows, runs offline:  python examples/penguins.py

Claim: "Penguins with deeper bills are heavier."

Inside every species that is true. Pooled over species the relationship runs the other way,
because species differ in both bill depth and body mass. A score that ranks correctly inside
each unit and reverses when pooled is the most common way a per-group result gets misused.

Data: Palmer Archipelago penguins (Gorman, Williams & Fraser 2014, PLoS ONE 9:e90081),
packaged by Horst, Hill & Gorman as `palmerpenguins`, released CC0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullius import Study, audit, render  # noqa: E402
from nullius.html import to_html  # noqa: E402


def build() -> Study:
    df = pd.read_csv(Path(__file__).parent / "data" / "penguins.csv")
    df = df[["species", "bill_depth_mm", "bill_length_mm", "flipper_length_mm", "body_mass_g"]].dropna()
    return Study(df=df, outcome="body_mass_g", claimed=["bill_depth_mm"], group="species",
                 claim="Penguins with deeper bills are heavier.")


if __name__ == "__main__":
    study = build()
    results = audit(study)
    print(render(study, results))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(to_html(study, results), encoding="utf-8")
        print("html report ->", sys.argv[1])
