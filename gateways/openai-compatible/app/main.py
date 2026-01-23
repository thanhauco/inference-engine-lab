"""OpenAI-compatible gateway.

A single front door that hides which engine serves a request. It exposes the
OpenAI schema, routes by model name, load-balances across replicas, and streams
responses straight through. Per-request metrics make routing observable.

Routes:
    GET  /health
    GET  /metrics
    GET  /v1/models
    POST /v1/chat/completions   (streaming + non-streaming)
    POST /v1/completions
    GET  /admin/pools
"""

from __future__ import annotations

import time

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from .router import Router

app = FastAPI(title="Inference Gateway (OpenAI-compatible)", version="0.1.0")
router = Router()
client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))

# ---- metrics --------------------------------------------------------------
NS = "gateway"
gw_requests = Counter("requests_total", "Requests", ["model", "route"], namespace=NS)
gw_errors = Counter("errors_total", "Upstream errors", ["model"], namespace=NS)
gw_latency = Histogram("request_seconds", "End-to-end latency", ["model"], namespace=NS)
gw_inflight = Gauge("inflight", "In-flight upstream requests", ["model"], namespace=NS)


@app.on_event("shutdown")
async def _shutdown() -> None:
    await client.aclose()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "models": router.models()}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/admin/pools")
async def pools() -> dict:
    return {
        model: [
            {"url": r.base_url, "inflight": r.inflight, "healthy": r.healthy}
            for r in pool.replicas
        ]
        for model, pool in router.pools.items()
    }


@app.get("/v1/models")
async def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "owned_by": "inference-lab"} for m in router.models()],
    }


async def _proxy(path: str, body: dict, model_field: str) -> Response:
    model = body.get(model_field)
    resolved, replica = router.pick_replica(model)
    body[model_field] = resolved
    stream = bool(body.get("stream"))
    url = f"{replica.base_url}{path}"

    gw_requests.labels(model=resolved, route=path).inc()
    replica.inflight += 1
    gw_inflight.labels(model=resolved).set(replica.inflight)
    started = time.perf_counter()

    try:
        if stream:
            return StreamingResponse(
                _stream_upstream(url, body, replica, resolved, started),
                media_type="text/event-stream",
            )
        resp = await client.post(url, json=body)
        gw_latency.labels(model=resolved).observe(time.perf_counter() - started)
        return JSONResponse(status_code=resp.status_code, content=resp.json())
    except Exception as exc:  # noqa: BLE001 - surface upstream failures cleanly
        gw_errors.labels(model=resolved).inc()
        return JSONResponse(status_code=502, content={"error": str(exc)})
    finally:
        if not stream:
            replica.inflight = max(0, replica.inflight - 1)
            gw_inflight.labels(model=resolved).set(replica.inflight)


async def _stream_upstream(url, body, replica, model, started):
    try:
        async with client.stream("POST", url, json=body) as resp:
            async for chunk in resp.aiter_raw():
                yield chunk
    finally:
        gw_latency.labels(model=model).observe(time.perf_counter() - started)
        replica.inflight = max(0, replica.inflight - 1)
        gw_inflight.labels(model=model).set(replica.inflight)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.json()
    return await _proxy("/v1/chat/completions", body, "model")


@app.post("/v1/completions")
async def completions(request: Request) -> Response:
    body = await request.json()
    return await _proxy("/v1/completions", body, "model")
