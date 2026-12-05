"""HTTP API: JSON answers, server-sent event streaming, health and reindex."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.pipeline import RagPipeline

logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}')
log = logging.getLogger("api")

STATIC = Path(__file__).resolve().parent.parent / "static" / "index.html"
state: dict[str, RagPipeline] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["rag"] = RagPipeline(settings)
    yield


app = FastAPI(title="Policy Assistant", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    access: Literal["public", "internal", "restricted"] = "public"


@app.middleware("http")
async def trace(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    log.info(
        "%s %s %s %dms rid=%s",
        request.method,
        request.url.path,
        response.status_code,
        int((time.perf_counter() - start) * 1000),
        rid,
    )
    return response


@app.get("/health")
def health() -> dict:
    rag = state["rag"]
    return {"status": "ok", "chunks": len(rag.retriever.chunks), "generator": type(rag.generator).__name__}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return state["rag"].ask(req.question, req.access).__dict__


@app.get("/ask/stream")
def ask_stream(question: str, access: Literal["public", "internal", "restricted"] = "public"):
    hits, tokens, _ = state["rag"].stream(question, access)

    def events():
        sources = [{"n": i, "title": h.chunk.title, "section": h.chunk.section} for i, h in enumerate(hits, 1)]
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        for token in tokens:
            yield f"data: {json.dumps(token)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/admin/reindex")
def reindex() -> dict:
    rag = state["rag"]
    rag.retriever = rag.build_index()
    return {"chunks": len(rag.retriever.chunks)}


@app.get("/")
def ui() -> FileResponse:
    return FileResponse(STATIC)
