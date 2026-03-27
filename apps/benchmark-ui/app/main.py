"""Benchmark UI: launch benchmark runs and compare engines side by side.

Runs the benchmark modules in-process via subprocess against the configured
gateway, captures their JSON output, and renders a comparison table.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")


def _find_repo_root() -> str:
    """Locate a directory containing the ``benchmarks`` package.

    Works both in the container (``/app/benchmarks``) and in the local repo
    layout (``<root>/benchmarks``) without hardcoding a level count.
    """
    here = os.path.dirname(__file__)
    candidates = [
        os.getenv("BENCH_ROOT", ""),
        os.path.abspath(os.path.join(here, "..")),            # container: /app
        os.path.abspath(os.path.join(here, "..", "..", "..")),  # repo root
        os.getcwd(),
    ]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "benchmarks")):
            return c
    return os.path.abspath(os.path.join(here, "..", "..", ".."))


REPO_ROOT = _find_repo_root()
app = FastAPI(title="Benchmark UI", version="0.1.0")

BENCHMARKS = {
    "latency": ["--requests", "10", "--warmup", "2"],
    "throughput": ["--concurrency", "16", "--requests", "32"],
    "prefix_cache": ["--requests", "10"],
}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "gateway": GATEWAY_URL}


@app.post("/api/run")
async def run(request: Request) -> JSONResponse:
    body = await request.json()
    name = body.get("benchmark", "latency")
    model = body.get("model", "mock-llama3")
    if name not in BENCHMARKS:
        return JSONResponse(status_code=400, content={"error": f"unknown benchmark {name}"})

    with tempfile.NamedTemporaryFile("r", suffix=".json", delete=False) as tf:
        out_path = tf.name
    cmd = [
        sys.executable, "-m", f"benchmarks.{name}",
        "--base-url", GATEWAY_URL, "--model", model,
        "--out", out_path, *BENCHMARKS[name],
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        return JSONResponse(status_code=500, content={"error": proc.stderr[-2000:]})
    with open(out_path, encoding="utf-8") as f:
        return JSONResponse(content=json.load(f))


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_HTML


INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Inference Lab — Benchmarks</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; font-family:system-ui,sans-serif; background:#0d1117; color:#e6edf3; }
  header { padding:14px 20px; border-bottom:1px solid #30363d; }
  h1 { font-size:16px; margin:0; }
  main { max-width:980px; margin:0 auto; padding:20px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }
  select,input,button { background:#161b22; color:#e6edf3; border:1px solid #30363d; border-radius:6px; padding:8px; }
  button { background:#238636; border:0; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.5; }
  table { width:100%; border-collapse:collapse; margin-top:14px; }
  th,td { text-align:left; padding:8px 10px; border-bottom:1px solid #30363d; font-variant-numeric:tabular-nums; }
  th { opacity:.7; font-weight:600; font-size:12px; text-transform:uppercase; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; margin-top:14px; }
  .muted { opacity:.6; font-size:12px; }
</style></head>
<body>
<header><h1>Inference Engine Lab — Benchmarks</h1></header>
<main>
  <div class="row">
    <select id="bench">
      <option value="latency">latency</option>
      <option value="throughput">throughput</option>
      <option value="prefix_cache">prefix_cache</option>
    </select>
    <input id="model" value="mock-llama3" />
    <button id="run">Run benchmark</button>
    <span id="status" class="muted"></span>
  </div>
  <div id="results"></div>
</main>
<script>
const runBtn = document.getElementById('run');
const status = document.getElementById('status');
const results = document.getElementById('results');

runBtn.onclick = async () => {
  runBtn.disabled = true; status.textContent = 'running…';
  const body = { benchmark: document.getElementById('bench').value, model: document.getElementById('model').value };
  try {
    const r = await fetch('/api/run', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const j = await r.json();
    if (j.error) { status.textContent = 'error'; renderError(j.error); }
    else { status.textContent = 'done'; renderResult(j); }
  } catch (e) { status.textContent = 'error'; renderError(String(e)); }
  runBtn.disabled = false;
};

function renderError(msg) {
  const d = document.createElement('div'); d.className='card';
  d.innerHTML = '<b>Error</b><pre>'+msg+'</pre>'; results.prepend(d);
}

function renderResult(j) {
  const d = document.createElement('div'); d.className='card';
  let rows = '';
  for (const [k,v] of Object.entries(j.metrics||{})) {
    const val = typeof v === 'number' ? v.toLocaleString(undefined,{maximumFractionDigits:4}) : v;
    rows += '<tr><td>'+k+'</td><td>'+val+'</td></tr>';
  }
  d.innerHTML = '<b>'+j.name+'</b> <span class="muted">'+j.model+' @ '+j.base_url+'</span>'
    + '<table><thead><tr><th>metric</th><th>value</th></tr></thead><tbody>'+rows+'</tbody></table>';
  results.prepend(d);
}
</script>
</body></html>
"""
