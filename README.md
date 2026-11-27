# Nullius

*nullius in verba*: take nobody's word for it.

Nullius runs the controls an analysis left out. You give it a table and a one-line claim
("this score predicts that outcome"). It tries to break the claim with twelve executable
checks and reports each number before and after.

It does not re-run a paper's code. Tools that do that assume the author's analysis was the
right analysis. Nullius asks what the analysis did not compare against.

![tests](https://github.com/armixz/nullius/actions/workflows/tests.yml/badge.svg)

A real example, 342 rows of public data: "penguins with deeper bills are heavier". True inside
every species, reversed once the species are pooled.

![Nullius report for the penguins claim](docs/report.png)

## Install

```
pip install git+https://github.com/armixz/nullius
```

Python 3.10+, with numpy, pandas, scipy and scikit-learn. To run the examples and tests,
clone the repository instead:

```
git clone https://github.com/armixz/nullius && cd nullius
pip install -e ".[dev]"
python examples/penguins.py     # real data, runs offline
python examples/synthetic.py    # three planted cases with a known answer
pytest
```

## Use

In the browser, on your own machine:

```
python -m nullius ui
```

This opens a local page where you choose a table, pick the outcome, the claimed predictor and
the unit of analysis, and read the report. It listens on 127.0.0.1 only, so the table never
leaves your computer. "Load a built-in example" shows a full run without any data of your own.

Command line:

```
python -m nullius audit table.csv --outcome y --claimed my_score --unit protein
python -m nullius audit t.csv --outcome delta --claimed A --unit domain --derived "delta=A,G"
python -m nullius audit table.csv --outcome y --claimed my_score --unit protein --html report.html
```

The same output in the terminal:

![Terminal output](docs/penguins.png)

`--html` writes a single self-contained file you can open in a browser or send to a colleague
([example](docs/penguins_report.html)). `--json` writes the full numbers.

Python:

```python
import pandas as pd
from nullius import Study, audit, render

study = Study(
    df=pd.read_csv("table.csv"),
    outcome="y",                  # what the claim is about
    claimed=["my_score"],         # what the claim says carries the signal
    group="protein",              # unit of analysis: protein, patient, plate, field of view
    claim="My score predicts y.",
)
print(render(study, audit(study)))
```

Every other numeric column is treated as a cheap rival unless you pass `rival=[...]`.
Optional fields: `kind="contrast"` for a paired difference rather than a predictor,
`derived_from={"delta": ["A", "G"]}` when the outcome is computed from measured columns,
`negative_control=<table>` for a cohort where the exposure is only a label, and
`stratify="density"` for the covariate to match on.

## The controls

| control | the question it asks |
|---|---|
| `baseline_sufficiency` | Does something cheap and obvious do just as well? |
| `pooled_vs_within` | Does the score survive being pooled across units, the way it gets used? |
| `group_heterogeneity` | Is the spread across units more than sampling noise explains? |
| `unit_identity_baseline` | Does knowing which unit a row came from predict the outcome as well as the score? |
| `selection_on_outcome` | Is the outcome being regressed on one of the measurements it is made of? |
| `outcome_is_threshold` | Is the binary outcome just a cutoff on one of the columns? |
| `negative_control_cohort` | Does the same contrast appear where the exposure is only a label? |
| `label_circularity` | Is a categorical label a binned copy of a numeric column already in the table? |
| `composition_confound` | Is a "within-unit" comparison secretly between units? |
| `label_permutation` | How large does the effect look when the labels carry no information? |
| `dynamic_range` | Can the outcome express what is claimed? |
| `identity_leakage` | Would a random split put the same entity on both sides? |

## How well it works, including where it failed

Where this came from: 22 claims in computational biology were tested by hand over a week,
each pre-registered, with 58 controls recorded along with whether each one changed the
verdict. Comparing against a cheap rival changed the verdict 9 times out of 9. Placebo
controls ran 5 times and never killed a claim. The engine automates the controls from that
record that can be run on a table.

| test | result | how much to trust it |
|---|---|---|
| Development set, 7 cases, 2 labs | 7 of 7 | Optimistic. The engine was built while looking at these. |
| Held-out, engine frozen first, 5 cases | 3 correct, 1 miss, 1 not scoreable | The miss was predicted in advance. The unscoreable case was a labelling error in the test, not the engine. |
| Blind round 1, public tables from one paper, 4 audits | **4 of 7 kills were false alarms** | The most important number here. Version 1 scored 8-row units and misread consistently negative predictors. |
| Blind round 2, after fixes, 5 audits | 5 of 5 pre-written predictions, no false alarm | A weak test: the tables are siblings of round 1. |

The table describes versions 0.1 (frozen) and 0.2. Version 0.3 softened two rules (a tie
with a rival is a dent, not a kill; rounded outcomes are no longer flagged) and every audit was
re-run: no verdict changed.

The pre-registrations are in `validation/PREREG_heldout.md` and `validation/PREREG_round2.md`.
Every audit is in `validation/reports/` as JSON. The source tables belong to their authors and
are not redistributed; `validation/*.py` shows how each study was built and reads them from
`NULLIUS_DATA`.

## Limits

- **A kill is a lead, not a finding.** Read the control's numbers before believing it. On
  data shapes it has not seen, expect false alarms.
- **You do the hard part.** Choosing the outcome, the unit of analysis and the rivals decides
  the result. Nullius does not read papers or code.
- **About half of what kills real claims is out of reach** of any table-level tool:
  replication on new data, prior art, and artefacts in how the data were collected.
- Controls are for one outcome column and tabular data. No images, sequences or model training.
- `negative_control_cohort` needs you to supply the cohort. It does not find one.
- Rank statistics only: AUROC for binary outcomes, Spearman for continuous ones.

## Add a control

Subclass `Control`, set `name`, `family` and `question`, implement `applies(study)` and
`run(study)`, and append it to `BATTERY` in `nullius/controls.py`. Return a `ControlResult`
with a verdict of `survived`, `shrank` or `refuted` and the number before and after.
A new control should come with a synthetic case in `examples/` where the answer is known,
and one where it must stay quiet.

## License

MIT.
