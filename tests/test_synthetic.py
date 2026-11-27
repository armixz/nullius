"""The engine must kill planted artefacts and let a real effect through."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from nullius import audit, verdict_of  # noqa: E402
import synthetic  # noqa: E402


def _by_name(results):
    return {r.name: r for r in results}


def test_cheap_rival_kills_the_fancy_score():
    res = audit(synthetic.case_a())
    assert verdict_of(res) == "REFUTED"
    assert _by_name(res)["baseline_sufficiency"].verdict == "refuted"


def test_scores_at_unit_offsets_lose_when_pooled():
    r = _by_name(audit(synthetic.case_a()))["pooled_vs_within"]
    assert r.verdict in {"refuted", "shrank"}
    assert r.after < r.before


def test_a_real_effect_survives():
    res = audit(synthetic.case_b())
    assert verdict_of(res) != "REFUTED"
    assert _by_name(res)["baseline_sufficiency"].verdict == "survived"
    assert _by_name(res)["label_permutation"].verdict == "survived"


def test_regressing_a_difference_on_its_own_component_is_caught():
    res = audit(synthetic.case_c())
    assert _by_name(res)["selection_on_outcome"].verdict == "refuted"


def test_real_data_simpson_reversal_is_caught():
    import penguins
    r = _by_name(audit(penguins.build()))["pooled_vs_within"]
    assert r.verdict == "refuted"
    assert r.before > 0.5 and r.after < 0


def test_html_report_is_self_contained():
    from nullius import to_html
    study = synthetic.case_a()
    html = to_html(study, audit(study))
    assert html.startswith("<!doctype html>") and "REFUTED" in html
    assert "http://" not in html and "https://" not in html
