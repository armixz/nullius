# Held-out evaluation, pre-registered 28 Nov 2026 (written before any held-out case was run)

Engine frozen at sha256(core.py+controls.py+report.py) = f15ca9b86a05c76c. No engine change is allowed
between this file and the held-out run. Later changes are a new version, untested.

Dev set (used while building, so optimistic): 7 cases, 2 labs, 7/7 after the last fix.

Held-out cases: tables the engine has never been run on. Verdicts come from cases/corpus.json.

| id | lab | claim | corpus verdict / killer family | my prediction for the engine |
|---|---|---|---|---|
| H1 state-zeroshot | vcell (3rd lab) | Arc State predicts knock-down effects in an unseen cell line | refuted / baseline_sufficiency (cross-line lookup) | HIT: baseline_sufficiency refutes |
| H2 pdz-calls | affinity (4th lab) | binary interaction calls reflect a detection decision, not a hand-set line | refuted / measurement_artifact | MISS: no control checks an outcome that is a threshold of one feature |
| H3 gate3 | insertion | ProDomino predicts insertion tolerance in TEM-1, DHFR, Kir2.1 | cheap structural feature matches or beats it / baseline_sufficiency | HIT: baseline_sufficiency refutes or dents |
| H4 trust-signal | vcell | agreement-with-lookup (S1) ranks State's accuracy | shrank / baseline_sufficiency (effect size S2 does as well) | HIT: baseline_sufficiency refutes or dents |
| H5 loser-neighbour (negative) | tissue | wild-type cells next to loser cells divide more (RR 1.117; control RR 1.008) | real but small; its negative control PASSED | HIT: negative_control_cohort survives and the claim is not refuted |

Scoring: same rule as benchmark.py. A corpus "refuted" needs an engine kill in the expected
family; a corpus "shrank" needs a kill or dent in that family; H5 is a hit only if nothing kills it.
Predicted score: 4 of 5.
