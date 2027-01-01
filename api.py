"""FastAPI backend for the RAG pipeline: text now, voice next."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from src.pipeline import build_pipeline, Pipeline

pipeline: Optional[Pipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = build_pipeline()
    yield


app = FastAPI(lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: List[str]


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "num_documents": pipeline.num_documents if pipeline else 0
    }


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    result = await run_in_threadpool(pipeline.ask, request.question)
    sources = [doc.page_content for doc in result["retrieved_docs"]]
    return AskResponse(answer=result["answer"], sources=sources)

@app.post("/ask/stream")
async def ask_stream(request: AskRequest):
    """Same question, but the answer arrives piece by piece (Server-Sent Events)."""
    def event_stream():
        for event in pipeline.stream(request.question):
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.get("/")
async def get():
    page = Path("static/index.html")
    if not page.exists():
        return HTMLResponse("<h1>static/index.html not found</h1>", status_code=404)
    return HTMLResponse(page.read_text(encoding="utf-8"))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            question = await websocket.receive_text()
            result = await run_in_threadpool(pipeline.ask, question)
            await websocket.send_text(result["answer"])
    except WebSocketDisconnect:
        pass
