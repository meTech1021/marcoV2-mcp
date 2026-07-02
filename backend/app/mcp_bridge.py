from __future__ import annotations

import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from app.log_context import get_request_id

logger = logging.getLogger(__name__)


def _server_parameters() -> StdioServerParameters:
    server_module = "app.mcp_server"
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", server_module],
        cwd=str(Path(__file__).resolve().parents[1]),
    )


@asynccontextmanager
async def mcp_session() -> ClientSession:
    params = _server_parameters()
    req_id = get_request_id()
    started = perf_counter()
    logger.info("MCP session starting req_id=%s (command=%s args=%s)", req_id, params.command, params.args)
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            logger.info("MCP session initialized req_id=%s", req_id)
            yield session
    elapsed_ms = int((perf_counter() - started) * 1000)
    logger.info("MCP session closed req_id=%s elapsed_ms=%s", req_id, elapsed_ms)


async def list_anthropic_tools(session: ClientSession) -> list[dict[str, Any]]:
    req_id = get_request_id()
    started = perf_counter()
    result = await session.list_tools()
    tools: list[dict[str, Any]] = []
    for tool in result.tools:
        tools.append(
            {
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": tool.inputSchema or {"type": "object", "properties": {}},
            }
        )
    elapsed_ms = int((perf_counter() - started) * 1000)
    logger.info(
        "MCP tools available req_id=%s count=%s elapsed_ms=%s names=%s",
        req_id,
        len(tools),
        elapsed_ms,
        ", ".join(tool["name"] for tool in tools) or "none",
    )
    return tools


async def call_tool(session: ClientSession, name: str, arguments: dict[str, Any]) -> str:
    req_id = get_request_id()
    started = perf_counter()
    arguments_json = json.dumps(arguments, ensure_ascii=False)
    if len(arguments_json) > 800:
        arguments_json = arguments_json[:800] + "...<truncated>"
    logger.info("MCP call start req_id=%s tool=%s args=%s", req_id, name, arguments_json)
    result = await session.call_tool(name, arguments)
    chunks: list[str] = []
    for content in result.content:
        text_value = getattr(content, "text", None)
        if text_value:
            chunks.append(text_value)
            continue
        serialized = content.model_dump() if hasattr(content, "model_dump") else str(content)
        chunks.append(json.dumps(serialized, ensure_ascii=False))

    rendered = "\n".join(chunks) if chunks else "{}"
    elapsed_ms = int((perf_counter() - started) * 1000)
    logger.info(
        "MCP call done req_id=%s tool=%s result_chars=%s elapsed_ms=%s",
        req_id,
        name,
        len(rendered),
        elapsed_ms,
    )
    return rendered
