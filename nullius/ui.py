"""A local browser interface:  python -m nullius ui

Runs on this machine only (127.0.0.1). The table never leaves the computer: the page
hands the file to this process, which runs the audit and returns the report.
Standard library only, so it adds no dependency.
"""

from __future__ import annotations

import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

from .core import Study
from .html import to_html
from .report import audit, verdict_of

MAX_BODY = 200 * 1024 * 1024

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nullius</title>
<style>
:root{--bg:#fff;--ink:#101418;--mute:#4a5460;--rule:#d5dae0;--soft:#f3f5f7;--err:#9c1c14;--on:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#101418;--ink:#eef1f4;--mute:#a7b0ba;--rule:#2b333c;--soft:#1a2027;--err:#ff8f85;--on:#101418}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Inter,system-ui,-apple-system,"Segoe UI",sans-serif}
.w{max-width:70rem;margin:0 auto;padding:0 16px}
header{padding:1.1rem 0;display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap}
.brand{font-weight:700;font-size:1.3rem;letter-spacing:-.02em}
.local{font-size:.85rem;color:var(--mute)}
h1{font-size:clamp(2rem,6vw,3.4rem);line-height:1;letter-spacing:-.04em;margin:1.5rem 0 .6rem}
.sub{color:var(--mute);max-width:38em;margin:0 0 2rem}
.card{background:var(--soft);border-radius:16px;padding:1.3rem;display:flex;flex-direction:column;gap:1.1rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:1rem}
.f{display:flex;flex-direction:column;gap:.3rem;min-width:0}
label{font-size:.88rem;font-weight:600}
.hint{font-size:.8rem;color:var(--mute)}
select,input[type=text],input[type=file]{min-height:44px;width:100%;padding:.55rem .7rem;border:1px solid var(--rule);border-radius:10px;background:var(--bg);color:var(--ink);font:inherit}
button{min-height:44px;padding:0 1.3rem;border-radius:22px;border:1px solid var(--ink);background:var(--bg);color:var(--ink);font:inherit;font-weight:500;cursor:pointer}
button.primary{background:var(--ink);color:var(--on)}
button:disabled{opacity:.45;cursor:not-allowed}
:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
.actions{display:flex;gap:.7rem;flex-wrap:wrap;align-items:center}
#status{color:var(--mute);font-size:.92rem}#status.err{color:var(--err)}
#result{margin:2rem 0 3rem}
iframe{width:100%;height:80vh;border:1px solid var(--rule);border-radius:16px;background:var(--bg)}
</style></head><body><div class="w">
<header><span class="brand">Nullius</span><span class="local">Runs on this computer. Your table is not uploaded anywhere.</span></header>
<h1>What claim do you want to test?</h1>
<p class="sub">Choose a table, say which column the claim is about and which column is supposed to explain it. Nullius runs the controls the analysis left out.</p>

<form class="card" id="form">
  <div class="grid">
    <div class="f"><label for="file">Table</label><input type="file" id="file" accept=".csv,.tsv,.txt,text/csv">
      <span class="hint">CSV or TSV with a header row.</span></div>
    <div class="f"><label for="claim">The claim, in one sentence</label><input type="text" id="claim" placeholder="My score predicts the outcome.">
      <span class="hint">Only used as the title of the report.</span></div>
  </div>
  <div class="grid">
    <div class="f"><label for="outcome">Outcome</label><select id="outcome" disabled></select>
      <span class="hint">What the claim is about.</span></div>
    <div class="f"><label for="claimed">Claimed predictor</label><select id="claimed" disabled></select>
      <span class="hint">What the claim says carries the signal. Other numeric columns become cheap rivals.</span></div>
    <div class="f"><label for="unit">Unit of analysis</label><select id="unit" disabled></select>
      <span class="hint">Protein, patient, plate, species. Optional but most controls need it.</span></div>
    <div class="f"><label for="kind">Kind of claim</label><select id="kind">
      <option value="prediction">Prediction</option>
      <option value="contrast">Difference between two groups</option></select>
      <span class="hint">For a difference, the predictor is a 0/1 column, and a better predictor elsewhere does not refute it.</span></div>
  </div>
  <div class="actions">
    <button type="submit" class="primary" id="run" disabled>Run controls</button>
    <button type="button" id="example">Load a built-in example</button>
    <span id="status" role="status"></span>
  </div>
</form>

<div id="result" hidden>
  <div class="actions" style="margin-bottom:.8rem">
    <button type="button" id="save">Save report as HTML</button>
    <span class="hint" id="saved"></span>
  </div>
  <iframe id="frame" title="Audit report"></iframe>
</div>
</div>
<script>
const $ = id => document.getElementById(id);
let csv = "", report = "";
const say = (t, err) => { $("status").textContent = t; $("status").className = err ? "err" : ""; };

async function post(path, body, type) {
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": type}, body});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || "Request failed");
  return j;
}
function fill(sel, cols, blank) {
  sel.replaceChildren();
  if (blank) { const o = document.createElement("option"); o.value = ""; o.textContent = blank; sel.append(o); }
  for (const c of cols) { const o = document.createElement("option"); o.value = c.name; o.textContent = c.name + (c.numeric ? "" : "  (text)"); sel.append(o); }
  sel.disabled = false;
}
async function loadTable(text, guess) {
  csv = text; say("Reading columns…");
  try {
    const j = await post("/columns", text, "text/plain");
    const num = j.columns.filter(c => c.numeric);
    fill($("outcome"), num); fill($("claimed"), num);
    fill($("unit"), j.columns.filter(c => c.groupable), "None");
    if (guess) { for (const k of ["outcome", "claimed", "unit"]) if (guess[k]) $(k).value = guess[k]; if (guess.claim) $("claim").value = guess.claim; }
    else if (num.length > 1) $("claimed").value = num[1].name;
    $("run").disabled = false;
    say(j.rows.toLocaleString() + " rows, " + j.columns.length + " columns.");
  } catch (e) { say(e.message, true); }
}
$("file").addEventListener("change", async ev => { const f = ev.target.files[0]; if (f) loadTable(await f.text()); });
$("example").addEventListener("click", async () => {
  say("Loading example…");
  const j = await (await fetch("/example")).json();
  loadTable(j.csv, j);
});
$("form").addEventListener("submit", async ev => {
  ev.preventDefault();
  if (!csv) return;
  if ($("outcome").value === $("claimed").value) { say("Outcome and predictor must be different columns.", true); return; }
  $("run").disabled = true; say("Running controls. Large tables can take a minute…");
  try {
    const j = await post("/audit", JSON.stringify({csv, outcome: $("outcome").value, claimed: $("claimed").value,
      unit: $("unit").value, kind: $("kind").value, claim: $("claim").value}), "application/json");
    report = j.html; $("frame").srcdoc = report; $("result").hidden = false; $("saved").textContent = "";
    say("Done: " + j.verdict + "."); $("result").scrollIntoView({behavior: "smooth"});
  } catch (e) { say(e.message, true); }
  $("run").disabled = false;
});
$("save").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([report], {type: "text/html"}));
  a.download = "nullius-report.html"; a.click(); URL.revokeObjectURL(a.href);
  $("saved").textContent = "Saved to your downloads folder.";
});
</script></body></html>
"""


def _read_table(text: str) -> pd.DataFrame:
    head = text[:4096].splitlines()[0] if text else ""
    sep = "\t" if head.count("\t") > head.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def describe(text: str) -> dict:
    df = _read_table(text)
    cols = []
    for c in df.columns:
        numeric = bool(pd.api.types.is_numeric_dtype(df[c]))
        nun = int(df[c].nunique(dropna=True))
        cols.append({"name": str(c), "numeric": numeric,
                     "groupable": bool(2 <= nun <= max(2, len(df) // 4))})
    return {"rows": int(len(df)), "columns": cols}


def run(payload: dict) -> dict:
    df = _read_table(payload["csv"])
    outcome, claimed = payload["outcome"], payload["claimed"]
    unit = payload.get("unit") or None
    for c in (outcome, claimed, unit):
        if c and c not in df.columns:
            raise ValueError(f"column not found: {c}")
    study = Study(df=df, outcome=outcome, claimed=[claimed], group=unit,
                  kind=payload.get("kind") or "prediction",
                  claim=(payload.get("claim") or "").strip() or f"{claimed} explains {outcome}.")
    results = audit(study)
    return {"verdict": verdict_of(results), "html": to_html(study, results)}


def example() -> dict:
    """A planted case: a fancy score that a cheap feature beats and that sits at a
    different offset in every unit."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(30):
        level = rng.normal(0, 1.5)
        z = rng.normal(size=120)
        rows.append(pd.DataFrame({
            "unit": f"u{u:02d}",
            "outcome": z + level + rng.normal(0, 0.5, 120),
            "cheap_feature": z + rng.normal(0, 0.6, 120),
            "fancy_score": 0.5 * z + rng.normal(0, 1.0, 120) - 1.2 * level,
        }))
    df = pd.concat(rows, ignore_index=True).round(4)
    return {"csv": df.to_csv(index=False), "outcome": "outcome", "claimed": "fancy_score",
            "unit": "unit", "claim": "The fancy score predicts the outcome."}


class Handler(BaseHTTPRequestHandler):
    server_version = "nullius"

    def log_message(self, *args) -> None:   # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/example":
            self._json(200, example())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._json(413, {"error": "the table is empty or larger than 200 MB"})
            body = self.rfile.read(n).decode("utf-8", errors="replace")
            if self.path == "/columns":
                return self._json(200, describe(body))
            if self.path == "/audit":
                return self._json(200, run(json.loads(body)))
            self._json(404, {"error": "not found"})
        except Exception as exc:   # show the reason in the page instead of a dead request
            self._json(400, {"error": f"{type(exc).__name__}: {exc}"})


def make_server(port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(port: int = 8765, open_browser: bool = True) -> None:
    srv = make_server(port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Nullius is running at {url}  (Ctrl+C to stop). Nothing leaves this computer.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
