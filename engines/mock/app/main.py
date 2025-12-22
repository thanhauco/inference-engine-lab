"""Mock inference engine — OpenAI-compatible FastAPI server.

Exposes the same surface the real engines do, so the gateway, benchmarks, and UIs
work unchanged:

    GET  /health
    GET  /metrics                 (Prometheus)
    GET  /v1/models
    POST /v1/chat/completions     (streaming + non-streaming)
    POST /v1/completions
    GET  /admin/stats             (scheduler/cache introspection)
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from .scheduler import Request, Scheduler
from .speculative import SpeculativeDecoder
from .tokenizer import tokenizer

MODEL_NAME = os.getenv("MOCK_MODEL_NAME", "mock-llama3")
ENGINE_NAME = os.getenv("ENGINE_NAME", "mock")

scheduler = Scheduler(
    max_batch=int(os.getenv("MAX_BATCH", "16")),
    enable_prefix_cache=os.getenv("ENABLE_PREFIX_CACHE", "1") == "1",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler.start()
    yield
    await scheduler.stop()


app = FastAPI(title="Mock Inference Engine", version="0.1.0", lifespan=lifespan)


# ---- schemas --------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[ChatMessage]
    max_tokens: int = 128
    stream: bool = False
    temperature: float = 1.0


class CompletionRequest(BaseModel):
    model: str = MODEL_NAME
    prompt: str
    max_tokens: int = 128
    stream: bool = False


# ---- helpers --------------------------------------------------------------
def _flatten(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages)


async def _make_request(prompt: str, model: str, max_tokens: int) -> Request:
    req = Request(
        rid=str(uuid.uuid4()),
        prompt_token_ids=tokenizer.encode(prompt),
        max_tokens=max_tokens,
        model=model,
    )
    await scheduler.submit(req)
    return req


async def _collect(req: Request) -> list[int]:
    tokens: list[int] = []
    while True:
        tok = await req.queue.get()
        if tok is None:
            break
        tokens.append(tok)
    return tokens


# ---- routes ---------------------------------------------------------------
@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "engine": ENGINE_NAME, "model": MODEL_NAME}


@app.get("/metrics")
async def prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models")
async def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "owned_by": ENGINE_NAME}],
    }


@app.get("/admin/stats")
async def admin_stats() -> dict:
    return {"engine": ENGINE_NAME, "model": MODEL_NAME, **scheduler.stats()}


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest):
    prompt = _flatten(body.messages)
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if body.stream:
        return StreamingResponse(
            _stream_chat(prompt, body, cid, created),
            media_type="text/event-stream",
        )

    req = await _make_request(prompt, body.model, body.max_tokens)
    tokens = await _collect(req)
    text = tokenizer.decode(tokens)
    return {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": body.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(tokenizer.encode(prompt)),
            "completion_tokens": len(tokens),
            "total_tokens": len(tokenizer.encode(prompt)) + len(tokens),
        },
    }


async def _stream_chat(prompt: str, body: ChatRequest, cid: str, created: int):
    req = await _make_request(prompt, body.model, body.max_tokens)

    def chunk(delta: dict, finish: str | None = None) -> str:
        payload = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": body.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    yield chunk({"role": "assistant"})
    while True:
        tok = await req.queue.get()
        if tok is None:
            break
        piece = tokenizer.decode([tok])
        if piece:
            yield chunk({"content": piece + " "})
    yield chunk({}, finish="stop")
    yield "data: [DONE]\n\n"


@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    req = await _make_request(body.prompt, body.model, body.max_tokens)
    tokens = await _collect(req)
    text = tokenizer.decode(tokens)
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:24]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": body.model,
        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": len(tokenizer.encode(body.prompt)),
            "completion_tokens": len(tokens),
            "total_tokens": len(tokenizer.encode(body.prompt)) + len(tokens),
        },
    }


@app.post("/admin/speculative")
async def simulate_speculative(num_tokens: int = 128, draft_len: int = 4, acceptance: float = 0.7):
    """Run the speculative-decoding simulator and return acceptance/speedup."""
    dec = SpeculativeDecoder(draft_len=draft_len, acceptance=acceptance, seed=0)
    result = dec.run(num_tokens)
    return {
        "num_tokens": num_tokens,
        "draft_len": draft_len,
        "acceptance_target": acceptance,
        "proposed": result.proposed,
        "accepted": result.accepted,
        "acceptance_rate": round(result.acceptance_rate, 4),
        "target_passes": result.target_passes,
        "speedup": round(dec.speedup_vs_autoregressive(result, num_tokens), 3),
    }
