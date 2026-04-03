"""Chat UI: a minimal streaming chat front end for the gateway.

Serves a single HTML page and proxies chat completions (with SSE streaming) to the
gateway so the browser never needs CORS or the gateway URL directly.
"""

from __future__ import annotations

import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")
app = FastAPI(title="Chat UI", version="0.1.0")
client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))


@app.on_event("shutdown")
async def _shutdown() -> None:
    await client.aclose()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "gateway": GATEWAY_URL}


@app.get("/api/models")
async def models() -> dict:
    resp = await client.get(f"{GATEWAY_URL}/v1/models")
    return resp.json()


@app.post("/api/chat")
async def chat(request: Request) -> StreamingResponse:
    body = await request.json()
    body["stream"] = True

    async def gen():
        async with client.stream(
            "POST", f"{GATEWAY_URL}/v1/chat/completions", json=body
        ) as resp:
            async for chunk in resp.aiter_raw():
                yield chunk

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_HTML


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Inference Lab — Chat</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; }
  header { padding: 12px 20px; border-bottom: 1px solid #30363d; display: flex; gap: 12px; align-items: center; }
  header h1 { font-size: 16px; margin: 0; font-weight: 600; }
  select { background: #161b22; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px; }
  #log { padding: 20px; max-width: 820px; margin: 0 auto; }
  .msg { padding: 12px 16px; border-radius: 10px; margin: 10px 0; white-space: pre-wrap; line-height: 1.5; }
  .user { background: #1f6feb33; border: 1px solid #1f6feb55; }
  .assistant { background: #161b22; border: 1px solid #30363d; }
  .role { font-size: 11px; text-transform: uppercase; opacity: .6; margin-bottom: 4px; }
  footer { position: sticky; bottom: 0; background: #0d1117; border-top: 1px solid #30363d; padding: 12px; }
  .bar { max-width: 820px; margin: 0 auto; display: flex; gap: 8px; }
  textarea { flex: 1; resize: none; background: #161b22; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 10px; font-family: inherit; }
  button { background: #238636; color: white; border: 0; border-radius: 8px; padding: 0 18px; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
</style>
</head>
<body>
<header>
  <h1>Inference Engine Lab — Chat</h1>
  <select id="model"></select>
</header>
<div id="log"></div>
<footer>
  <div class="bar">
    <textarea id="input" rows="2" placeholder="Ask something… (Enter to send, Shift+Enter for newline)"></textarea>
    <button id="send">Send</button>
  </div>
</footer>
<script>
const log = document.getElementById('log');
const input = document.getElementById('input');
const send = document.getElementById('send');
const modelSel = document.getElementById('model');

async function loadModels() {
  try {
    const r = await fetch('/api/models'); const j = await r.json();
    (j.data || []).forEach(m => {
      const o = document.createElement('option'); o.value = m.id; o.textContent = m.id; modelSel.appendChild(o);
    });
  } catch (e) { const o = document.createElement('option'); o.textContent = 'mock-llama3'; modelSel.appendChild(o); }
}

function addMsg(role, text) {
  const d = document.createElement('div'); d.className = 'msg ' + role;
  d.innerHTML = '<div class="role">' + role + '</div><span></span>';
  d.querySelector('span').textContent = text; log.appendChild(d);
  window.scrollTo(0, document.body.scrollHeight); return d.querySelector('span');
}

async function sendMessage() {
  const content = input.value.trim(); if (!content) return;
  input.value = ''; send.disabled = true;
  addMsg('user', content);
  const out = addMsg('assistant', '');
  const resp = await fetch('/api/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: modelSel.value, messages: [{ role: 'user', content }] })
  });
  const reader = resp.body.getReader(); const dec = new TextDecoder();
  let buf = '';
  while (true) {
    const { done, value } = await reader.read(); if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf('\\n\\n')) >= 0) {
      const line = buf.slice(0, idx).trim(); buf = buf.slice(idx + 2);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') continue;
      try { const j = JSON.parse(data); const delta = j.choices?.[0]?.delta?.content; if (delta) out.textContent += delta; } catch (e) {}
      window.scrollTo(0, document.body.scrollHeight);
    }
  }
  send.disabled = false; input.focus();
}

send.onclick = sendMessage;
input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } });
loadModels();
</script>
</body>
</html>
"""
