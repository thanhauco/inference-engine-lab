"""Admin console: engine health, routing table, cache stats, live metrics."""

from __future__ import annotations

import os

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")
ENGINE_URL = os.getenv("ENGINE_URL", "http://localhost:9000")
app = FastAPI(title="Admin Console", version="0.1.0")
client = httpx.AsyncClient(timeout=10.0)


@app.on_event("shutdown")
async def _shutdown() -> None:
    await client.aclose()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "gateway": GATEWAY_URL, "engine": ENGINE_URL}


@app.get("/api/overview")
async def overview() -> dict:
    out: dict = {"gateway": {}, "engine": {}, "pools": {}}
    try:
        out["gateway"] = (await client.get(f"{GATEWAY_URL}/health")).json()
    except Exception as exc:  # noqa: BLE001
        out["gateway"] = {"error": str(exc)}
    try:
        out["pools"] = (await client.get(f"{GATEWAY_URL}/admin/pools")).json()
    except Exception as exc:  # noqa: BLE001
        out["pools"] = {"error": str(exc)}
    try:
        out["engine"] = (await client.get(f"{ENGINE_URL}/admin/stats")).json()
    except Exception as exc:  # noqa: BLE001
        out["engine"] = {"error": str(exc)}
    return out


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_HTML


INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Inference Lab — Admin</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; font-family:system-ui,sans-serif; background:#0d1117; color:#e6edf3; }
  header { padding:14px 20px; border-bottom:1px solid #30363d; }
  h1 { font-size:16px; margin:0; }
  main { max-width:1000px; margin:0 auto; padding:20px; display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }
  .card h2 { font-size:13px; text-transform:uppercase; opacity:.7; margin:0 0 10px; }
  .kv { display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid #21262d; font-variant-numeric:tabular-nums; }
  .kv span:last-child { font-weight:600; }
  .bar { height:8px; background:#21262d; border-radius:4px; overflow:hidden; margin-top:6px; }
  .bar > i { display:block; height:100%; background:#238636; }
  .full { grid-column:1 / -1; }
  pre { white-space:pre-wrap; word-break:break-all; }
  .muted { opacity:.6; font-size:12px; }
</style></head>
<body>
<header><h1>Inference Engine Lab — Admin Console</h1> <span class="muted">refreshes every 2s</span></header>
<main>
  <div class="card"><h2>Gateway</h2><div id="gateway"></div></div>
  <div class="card"><h2>Engine — scheduler & cache</h2><div id="engine"></div></div>
  <div class="card full"><h2>Routing table (pools)</h2><div id="pools"></div></div>
</main>
<script>
function kv(label, value) { return '<div class="kv"><span>'+label+'</span><span>'+value+'</span></div>'; }
function bar(frac) { const p=Math.max(0,Math.min(1,frac))*100; return '<div class="bar"><i style="width:'+p+'%"></i></div>'; }

async function refresh() {
  let j; try { j = await (await fetch('/api/overview')).json(); } catch (e) { return; }
  const g = j.gateway||{};
  document.getElementById('gateway').innerHTML =
    kv('status', g.status||g.error||'?') + kv('models', (g.models||[]).join(', '));

  const e = j.engine||{};
  let eh = '';
  if (e.error) { eh = kv('error', e.error); }
  else {
    eh += kv('engine', e.engine) + kv('model', e.model);
    eh += kv('running batch', e.running + ' / ' + e.max_batch);
    eh += kv('waiting', e.waiting);
    eh += kv('KV blocks used', e.kv_blocks_used + ' / ' + e.kv_blocks_total);
    eh += bar((e.kv_utilization)||0);
    eh += kv('prefix hit ratio', ((e.prefix_hit_ratio||0)*100).toFixed(1) + '%');
    eh += kv('prefix hits / misses', (e.prefix_hits||0)+' / '+(e.prefix_misses||0));
  }
  document.getElementById('engine').innerHTML = eh;

  const p = j.pools||{}; let ph = '';
  if (p.error) ph = kv('error', p.error);
  else for (const [model, reps] of Object.entries(p)) {
    ph += '<div style="margin-bottom:8px"><b>'+model+'</b></div>';
    (reps||[]).forEach(r => { ph += kv(r.url, 'inflight '+r.inflight+(r.healthy?' ✓':' ✗')); });
  }
  document.getElementById('pools').innerHTML = ph || '<span class="muted">no pools</span>';
}
refresh(); setInterval(refresh, 2000);
</script>
</body></html>
"""
