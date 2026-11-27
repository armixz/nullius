# Blind round 2, pre-registered 28 Nov 2026 (written before v2 was run on any of these)

## Where v1 (frozen) ended up

- Dev set: 7 of 7 (optimistic; the engine was built while looking at these).
- Held-out: 3 hits, 1 miss (H2, predicted), 1 unscoreable. H4 is unscoreable because I applied
  the few-shot ground truth to zero-shot data; the engine's number (0.646) sits inside the
  corpus's zero-shot range (0.605 to 0.734), so "survives" is correct for that split.
- Blind external round 1 (X1 to X4, data deposited with Topolska et al., Nat Commun 2025):
  7 kills fired, **4 were false alarms on inspection**. X1: two, from scoring 8-row units.
  X2 and X4: group_heterogeneity read a consistently negative predictor as "wrong side of zero".
  2 kills were real (a cheap rival matches or beats ESM-1b in X2 and X3). 1 was a judgment call.

## v2

v1 plus: a unit-size guard, the direction fix, a softer dynamic_range, and two new controls
(outcome_is_threshold, unit_identity_baseline). All of it post hoc, written after seeing
the failures above. `cases/patch_v2.py` is the exact diff.

## Round 2 cases: tables the engine has NOT been run on. Predictions for v2

| id | table | claim under test | prediction |
|---|---|---|---|
| R1 | model5p_proteingym_ins | INDELi-E predicts insertion effects in ProteinGym domains | survives, no kill |
| R2 | esm1b_score_ins + Tsuboyama insertion dG | ESM-1b predicts insertion tolerance | baseline_sufficiency kills (pLDDT) |
| R3 | esm1v_predictions + ddG_ML | ESM-1v predicts substitution stability | baseline_sufficiency kills (burial or GEMME) |
| R4 | clinvar_ins_final | INDELi-E separates pathogenic from benign insertions | no kill from tiny units; decided by unit_identity_baseline, direction unknown |
| R5 | ddmut_predictions + ddG_ML | DDMut (supervised stability predictor) predicts ddG | survives against cheap rivals |

Success for v2: zero false alarms on inspection across R1 to R5, and no regression on the
dev and held-out sets.
