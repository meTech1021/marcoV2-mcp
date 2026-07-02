from __future__ import annotations

import asyncio
import json
import logging
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.agent import MarcoAgent
from app.config import get_settings
from app.log_context import set_request_id
from app.mcp_bridge import list_anthropic_tools, mcp_session
from app.schemas import ChatRequest, ChatResponse

settings = get_settings()
app = FastAPI(title="Marco MCP Prototype API", version="0.1.0")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

configured_origins = [origin.strip() for origin in settings.app_origin.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(set(configured_origins)),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=600,
)

agent = MarcoAgent()


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid4())
    set_request_id(request_id)
    started = perf_counter()
    logger.info(
        "REQ start id=%s method=%s path=%s client=%s",
        request_id,
        request.method,
        request.url.path,
        request.client.host if request.client else "unknown",
    )
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        elapsed_ms = int((perf_counter() - started) * 1000)
        logger.exception("REQ fail id=%s elapsed_ms=%s", request_id, elapsed_ms)
        raise

    elapsed_ms = int((perf_counter() - started) * 1000)
    response.headers["x-request-id"] = request_id
    logger.info(
        "REQ done id=%s status=%s elapsed_ms=%s",
        request_id,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    logger.info("Health check hit")
    return {"status": "ok"}


@app.get("/api/tools")
async def tools() -> dict[str, list[dict[str, str]]]:
    logger.info("Tools endpoint start")
    async with mcp_session() as session:
        tool_defs = await list_anthropic_tools(session)
    logger.info("Tools endpoint done count=%s", len(tool_defs))
    return {
        "tools": [
            {
                "name": tool["name"],
                "description": tool.get("description", ""),
            }
            for tool in tool_defs
        ]
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest) -> ChatResponse:
    logger.info("Chat endpoint start message_chars=%s", len(body.message))
    output_text, traces, source_quality, evidence_notice = await agent.chat(body.message)
    logger.info(
        "Chat endpoint done output_chars=%s tool_traces=%s source_quality=%s notice=%s",
        len(output_text),
        len(traces),
        source_quality,
        bool(evidence_notice),
    )
    return ChatResponse(
        output_text=output_text,
        tool_traces=traces,
        source_quality=source_quality,
        evidence_notice=evidence_notice,
    )


@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest) -> StreamingResponse:
    logger.info("Chat stream endpoint start message_chars=%s", len(body.message))

    async def event_stream():
        started = perf_counter()
        events = 0
        try:
            async for event in agent.chat_stream(body.message):
                events += 1
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except asyncio.CancelledError:
            elapsed_ms = int((perf_counter() - started) * 1000)
            logger.info("Chat stream endpoint cancelled elapsed_ms=%s events=%s", elapsed_ms, events)
            raise
        finally:
            elapsed_ms = int((perf_counter() - started) * 1000)
            logger.info("Chat stream endpoint done elapsed_ms=%s events=%s", elapsed_ms, events)

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
