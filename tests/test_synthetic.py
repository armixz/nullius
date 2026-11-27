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
    assert html.startswith("<!doctype html>") and "Refuted." in html
    assert "http://" not in html and "https://" not in html


def test_browser_interface_runs_an_audit_end_to_end():
    import json
    import threading
    import urllib.request
    from nullius import ui

    srv = ui.make_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % srv.server_address[1]
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "What claim do you want to test?" in page
        ex = json.loads(urllib.request.urlopen(base + "/example").read())
        cols = json.loads(urllib.request.urlopen(urllib.request.Request(
            base + "/columns", data=ex["csv"].encode(), method="POST")).read())
        assert cols["rows"] == 3600 and any(c["name"] == "unit" and c["groupable"] for c in cols["columns"])
        body = json.dumps({"csv": ex["csv"], "outcome": ex["outcome"], "claimed": ex["claimed"],
                           "unit": ex["unit"], "kind": "prediction", "claim": ex["claim"]}).encode()
        out = json.loads(urllib.request.urlopen(urllib.request.Request(
            base + "/audit", data=body, method="POST")).read())
        assert out["verdict"] == "REFUTED" and "Refuted." in out["html"]
    finally:
        srv.shutdown()
        srv.server_close()
