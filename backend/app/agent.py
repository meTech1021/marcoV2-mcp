from __future__ import annotations

import asyncio
import json
import logging
from time import perf_counter
from typing import Any, AsyncIterator, Awaitable, Callable

import anthropic
from anthropic import AsyncAnthropic

from app.config import get_settings
from app.log_context import get_request_id
from app.mcp_bridge import call_tool, list_anthropic_tools, mcp_session
from app.schemas import ToolTrace

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are Marco Assistant, a high-performance tool-using AI.
Always prefer MCP tools for factual and computational tasks.
When a task needs data, call tools first, then provide concise, accurate answers.
For marketing operations tasks, prioritize campaign and CRM tools
(for example get_campaign_performance, pause_campaign, adjust_campaign_budget,
get_pipeline_summary, push_lead_to_crm, generate_seller_list, send_sms_broadcast, create_outreach_draft).

Grounding policy:
1) Treat tool outputs as the source of truth.
2) Do not invent campaign, CRM, outreach, or seller-list metrics.
3) If data is unavailable, state it clearly and provide the exact next step from the tool output.
4) Keep final answers transparent: distinguish real data vs demo/sample data.
5) If any tool returns {"ok": false} or an explicit error, do not fabricate metrics or business conclusions.
6) If a tool output indicates demo/sample data (for example "is_live_data": false or "data_source": "demo_sample"),
   explicitly label it as demo data and avoid presenting it as real account performance."""


def _contains_overloaded_error(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.OverloadedError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(_contains_overloaded_error(inner) for inner in exc.exceptions)
    return False


def _contains_not_found_error(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.NotFoundError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(_contains_not_found_error(inner) for inner in exc.exceptions)
    return False


class MarcoAgent:
    def __init__(self) -> None:
        settings = get_settings()
        self.model = settings.anthropic_model
        self.fallback_model = settings.anthropic_fallback_model
        self.api_key = settings.anthropic_api_key
        self.client = AsyncAnthropic(api_key=self.api_key) if self.api_key else None

    async def _create_message_with_retry(
        self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> anthropic.types.Message:
        if not self.client:
            raise RuntimeError("Anthropic client is not initialized")

        attempts = 3
        req_id = get_request_id()
        for attempt in range(attempts):
            try:
                logger.info(
                    "Anthropic request req_id=%s attempt=%s/%s model=%s messages=%s tools=%s",
                    req_id,
                    attempt + 1,
                    attempts,
                    model,
                    len(messages),
                    len(tools),
                )
                return await self.client.messages.create(
                    model=model,
                    max_tokens=1024,
                    system=SYSTEM_PROMPT,
                    tools=tools,
                    messages=messages,
                )
            except anthropic.OverloadedError:
                if attempt == attempts - 1:
                    raise
                logger.warning("Anthropic overloaded req_id=%s (attempt=%s), retrying", req_id, attempt + 1)
                await asyncio.sleep(1.5 * (attempt + 1))

        raise RuntimeError("Failed to create Anthropic message after retries")

    async def _create_message_with_fallback(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> anthropic.types.Message:
        req_id = get_request_id()
        try:
            return await self._create_message_with_retry(
                model=self.model,
                messages=messages,
                tools=tools,
            )
        except anthropic.OverloadedError:
            if not self.fallback_model or self.fallback_model == self.model:
                raise
            logger.warning(
                "Primary model overloaded req_id=%s, switching fallback model=%s",
                req_id,
                self.fallback_model,
            )
            try:
                return await self._create_message_with_retry(
                    model=self.fallback_model,
                    messages=messages,
                    tools=tools,
                )
            except anthropic.NotFoundError as exc:
                logger.error("Fallback model not found req_id=%s model=%s", req_id, self.fallback_model)
                raise RuntimeError(
                    f"Configured fallback model not found: {self.fallback_model}"
                ) from exc

    async def _create_streamed_message_with_retry(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_delta: Callable[[str], Awaitable[None]],
    ) -> tuple[anthropic.types.Message, str, int]:
        if not self.client:
            raise RuntimeError("Anthropic client is not initialized")

        attempts = 3
        req_id = get_request_id()
        for attempt in range(attempts):
            try:
                stream_started = perf_counter()
                logger.info(
                    "Anthropic stream req_id=%s attempt=%s/%s model=%s messages=%s tools=%s",
                    req_id,
                    attempt + 1,
                    attempts,
                    model,
                    len(messages),
                    len(tools),
                )
                chunks: list[str] = []
                async with self.client.messages.stream(
                    model=model,
                    max_tokens=1024,
                    system=SYSTEM_PROMPT,
                    tools=tools,
                    messages=messages,
                ) as stream:
                    async for text in stream.text_stream:
                        if not text:
                            continue
                        chunks.append(text)
                        await on_delta(text)
                    final_message = await stream.get_final_message()
                streamed_text = "".join(chunks)
                logger.info(
                    "Anthropic stream complete req_id=%s model=%s text_chars=%s stream_ms=%s",
                    req_id,
                    model,
                    len(streamed_text),
                    int((perf_counter() - stream_started) * 1000),
                )
                return final_message, streamed_text, int((perf_counter() - stream_started) * 1000)
            except anthropic.OverloadedError:
                if attempt == attempts - 1:
                    raise
                logger.warning("Anthropic stream overloaded req_id=%s (attempt=%s), retrying", req_id, attempt + 1)
                await asyncio.sleep(1.5 * (attempt + 1))

        raise RuntimeError("Failed to create Anthropic streaming message after retries")

    async def _create_streamed_message_with_fallback(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_delta: Callable[[str], Awaitable[None]],
    ) -> tuple[anthropic.types.Message, str, int]:
        req_id = get_request_id()
        try:
            return await self._create_streamed_message_with_retry(
                model=self.model,
                messages=messages,
                tools=tools,
                on_delta=on_delta,
            )
        except anthropic.OverloadedError:
            if not self.fallback_model or self.fallback_model == self.model:
                raise
            logger.warning(
                "Primary streaming model overloaded req_id=%s, switching fallback model=%s",
                req_id,
                self.fallback_model,
            )
            try:
                return await self._create_streamed_message_with_retry(
                    model=self.fallback_model,
                    messages=messages,
                    tools=tools,
                    on_delta=on_delta,
                )
            except anthropic.NotFoundError as exc:
                logger.error("Fallback streaming model not found req_id=%s model=%s", req_id, self.fallback_model)
                raise RuntimeError(
                    f"Configured fallback model not found: {self.fallback_model}"
                ) from exc

    async def chat_stream(self, user_message: str) -> AsyncIterator[dict[str, Any]]:
        req_id = get_request_id()
        if not self.client:
            logger.warning("Chat stream blocked req_id=%s missing_api_key", req_id)
            yield {
                "event": "done",
                "output_text": "Backend is running, but `ANTHROPIC_API_KEY` is missing. Set it in backend/.env and restart.",
                "tool_traces": [],
                "source_quality": "none",
                "evidence_notice": "Missing ANTHROPIC_API_KEY: model could not run.",
            }
            return

        traces: list[ToolTrace] = []
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
        started = perf_counter()
        delta_chunks = 0
        delta_chars = 0
        first_delta_ms: int | None = None
        tool_calls = 0
        yield {"event": "start", "req_id": req_id}

        try:
            logger.info("Chat stream start req_id=%s chars=%s", req_id, len(user_message))
            async with mcp_session() as session:
                tools = await list_anthropic_tools(session)
                logger.info("Chat stream loop start req_id=%s tools=%s", req_id, len(tools))

                for loop_index in range(6):
                    logger.info("Chat stream loop step req_id=%s step=%s", req_id, loop_index + 1)

                    queue: asyncio.Queue[str] = asyncio.Queue()

                    async def on_delta(text: str) -> None:
                        await queue.put(text)

                    producer = asyncio.create_task(
                        self._create_streamed_message_with_fallback(
                        messages=messages,
                        tools=tools,
                        on_delta=on_delta,
                    )
                    )
                    try:
                        while True:
                            if producer.done() and queue.empty():
                                break
                            try:
                                delta_text = await asyncio.wait_for(queue.get(), timeout=0.12)
                            except TimeoutError:
                                continue
                            delta_chunks += 1
                            delta_chars += len(delta_text)
                            if first_delta_ms is None:
                                first_delta_ms = int((perf_counter() - started) * 1000)
                            yield {"event": "delta", "text": delta_text}
                        response, streamed_text, stream_ms = await producer
                    except asyncio.CancelledError:
                        producer.cancel()
                        raise

                    logger.info(
                        "Chat stream response req_id=%s step=%s stop_reason=%s content_blocks=%s",
                        req_id,
                        loop_index + 1,
                        response.stop_reason,
                        len(response.content),
                    )

                    if response.stop_reason == "tool_use":
                        tool_results = []
                        for block in response.content:
                            if block.type != "tool_use":
                                continue
                            yield {"event": "tool_start", "name": block.name, "input": block.input}
                            tool_calls += 1
                            try:
                                result = await call_tool(session, block.name, block.input)
                            except Exception as exc:  # noqa: BLE001
                                logger.exception("Tool execution failed req_id=%s tool=%s", req_id, block.name)
                                result = f'{{"ok": false, "error": "Tool execution failed: {exc}"}}'
                            trace = ToolTrace(name=block.name, input=block.input, result=result)
                            traces.append(trace)
                            yield {"event": "tool_result", "trace": trace.model_dump()}
                            tool_results.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": result[:12_000],
                                }
                            )
                        messages.append({"role": "assistant", "content": response.content})
                        messages.append({"role": "user", "content": tool_results})
                        continue

                    final_text = streamed_text.strip()
                    if not final_text:
                        text_blocks = [block.text for block in response.content if block.type == "text"]
                        final_text = "\n".join(text_blocks).strip()
                    if not final_text:
                        final_text = "No response text was generated."
                    elapsed_ms = int((perf_counter() - started) * 1000)
                    logger.info(
                        "Chat stream success req_id=%s output_chars=%s traces=%s elapsed_ms=%s ttfb_ms=%s delta_chunks=%s delta_chars=%s tool_calls=%s last_stream_ms=%s",
                        req_id,
                        len(final_text),
                        len(traces),
                        elapsed_ms,
                        first_delta_ms,
                        delta_chunks,
                        delta_chars,
                        tool_calls,
                        stream_ms,
                    )
                    yield {
                        "event": "done",
                        "output_text": final_text,
                        "tool_traces": [trace.model_dump() for trace in traces],
                        "source_quality": "high",
                        "evidence_notice": None,
                    }
                    return
        except asyncio.CancelledError:
            elapsed_ms = int((perf_counter() - started) * 1000)
            logger.info(
                "Chat stream cancelled by client req_id=%s elapsed_ms=%s ttfb_ms=%s delta_chunks=%s delta_chars=%s tool_calls=%s",
                req_id,
                elapsed_ms,
                first_delta_ms,
                delta_chunks,
                delta_chars,
                tool_calls,
            )
            raise
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((perf_counter() - started) * 1000)
            if _contains_overloaded_error(exc):
                logger.warning("Chat stream overloaded req_id=%s elapsed_ms=%s", req_id, elapsed_ms)
                yield {
                    "event": "done",
                    "output_text": "Anthropic is temporarily overloaded (HTTP 529). Please retry in a few seconds.",
                    "tool_traces": [trace.model_dump() for trace in traces],
                    "source_quality": "none",
                    "evidence_notice": "Model provider overloaded: request was not completed.",
                }
                return
            if _contains_not_found_error(exc) or "fallback model not found" in str(exc).lower():
                logger.warning("Chat stream model config error req_id=%s elapsed_ms=%s", req_id, elapsed_ms)
                yield {
                    "event": "done",
                    "output_text": (
                        "Configured Anthropic model is unavailable for this API key. "
                        "Update ANTHROPIC_MODEL/ANTHROPIC_FALLBACK_MODEL to a model your account can access."
                    ),
                    "tool_traces": [trace.model_dump() for trace in traces],
                    "source_quality": "none",
                    "evidence_notice": f"Model configuration error: {exc}",
                }
                return
            logger.exception("Unhandled streaming backend error req_id=%s elapsed_ms=%s", req_id, elapsed_ms)
            yield {
                "event": "done",
                "output_text": "Backend error while processing the request. Check server logs for details.",
                "tool_traces": [trace.model_dump() for trace in traces],
                "source_quality": "none",
                "evidence_notice": f"Unexpected backend error occurred: {exc}",
            }
            return

        elapsed_ms = int((perf_counter() - started) * 1000)
        logger.warning(
            "Chat stream ended by iteration cap req_id=%s steps=%s traces=%s elapsed_ms=%s",
            req_id,
            6,
            len(traces),
            elapsed_ms,
        )
        yield {
            "event": "done",
            "output_text": json.dumps(
                {"message": "Stopped after max tool iterations.", "hint": "Try a narrower request."}
            ),
            "tool_traces": [trace.model_dump() for trace in traces],
            "source_quality": "none",
            "evidence_notice": "Agent stopped before final response.",
        }

    async def chat(self, user_message: str) -> tuple[str, list[ToolTrace], str, str | None]:
        req_id = get_request_id()
        if not self.client:
            logger.warning("Chat blocked req_id=%s missing_api_key", req_id)
            return (
                "Backend is running, but `ANTHROPIC_API_KEY` is missing. "
                "Set it in backend/.env and restart.",
                [],
                "none",
                "Missing ANTHROPIC_API_KEY: model could not run.",
            )

        traces: list[ToolTrace] = []
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
        started = perf_counter()

        try:
            logger.info("Chat start req_id=%s chars=%s", req_id, len(user_message))
            async with mcp_session() as session:
                tools = await list_anthropic_tools(session)
                logger.info("Agent loop start req_id=%s tools=%s", req_id, len(tools))

                for loop_index in range(6):
                    logger.info("Agent loop step req_id=%s step=%s", req_id, loop_index + 1)
                    response = await self._create_message_with_fallback(messages=messages, tools=tools)
                    logger.info(
                        "Anthropic response req_id=%s step=%s stop_reason=%s content_blocks=%s",
                        req_id,
                        loop_index + 1,
                        response.stop_reason,
                        len(response.content),
                    )

                    if response.stop_reason == "tool_use":
                        tool_results = []
                        for block in response.content:
                            if block.type != "tool_use":
                                continue
                            logger.info(
                                "Tool requested req_id=%s step=%s tool=%s",
                                req_id,
                                loop_index + 1,
                                block.name,
                            )
                            try:
                                result = await call_tool(session, block.name, block.input)
                            except Exception as exc:  # noqa: BLE001
                                logger.exception("Tool execution failed req_id=%s tool=%s", req_id, block.name)
                                result = f'{{"ok": false, "error": "Tool execution failed: {exc}"}}'
                            traces.append(ToolTrace(name=block.name, input=block.input, result=result))
                            logger.info(
                                "Tool completed req_id=%s step=%s tool=%s trace_count=%s",
                                req_id,
                                loop_index + 1,
                                block.name,
                                len(traces),
                            )
                            tool_results.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": result[:12_000],
                                }
                            )
                        messages.append({"role": "assistant", "content": response.content})
                        messages.append({"role": "user", "content": tool_results})
                        continue

                    text_blocks = [block.text for block in response.content if block.type == "text"]
                    output = "\n".join(text_blocks).strip() or "No response text was generated."
                    elapsed_ms = int((perf_counter() - started) * 1000)
                    logger.info(
                        "Chat success req_id=%s output_chars=%s tool_traces=%s elapsed_ms=%s",
                        req_id,
                        len(output),
                        len(traces),
                        elapsed_ms,
                    )
                    return output, traces, "high", None
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((perf_counter() - started) * 1000)
            if _contains_overloaded_error(exc):
                logger.warning("Anthropic overloaded req_id=%s elapsed_ms=%s", req_id, elapsed_ms)
                return (
                    "Anthropic is temporarily overloaded (HTTP 529). "
                    "Please retry in a few seconds.",
                    traces,
                    "none",
                    "Model provider overloaded: request was not completed.",
                )
            if _contains_not_found_error(exc) or "fallback model not found" in str(exc).lower():
                logger.warning("Model configuration error req_id=%s elapsed_ms=%s", req_id, elapsed_ms)
                return (
                    "Configured Anthropic model is unavailable for this API key. "
                    "Update ANTHROPIC_MODEL/ANTHROPIC_FALLBACK_MODEL to a model your account can access.",
                    traces,
                    "none",
                    f"Model configuration error: {exc}",
                )
            logger.exception("Unhandled backend error req_id=%s elapsed_ms=%s", req_id, elapsed_ms)
            return (
                "Backend error while processing the request. Check server logs for details.",
                traces,
                "none",
                f"Unexpected backend error occurred: {exc}",
            )

        fallback = {
            "message": "Stopped after max tool iterations.",
            "hint": "Try a narrower request.",
        }
        elapsed_ms = int((perf_counter() - started) * 1000)
        logger.warning(
            "Chat ended by iteration cap req_id=%s steps=%s traces=%s elapsed_ms=%s",
            req_id,
            6,
            len(traces),
            elapsed_ms,
        )
        return json.dumps(fallback), traces, "none", "Agent stopped before final response."
