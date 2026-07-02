"use client";

import { FormEvent, KeyboardEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";

type ToolTrace = {
  name: string;
  input: Record<string, unknown>;
  result: string;
};

type ChatMessage = {
  role: "user" | "assistant";
  text: string;
  traces?: ToolTrace[];
  sourceQuality?: "high" | "medium" | "low" | "none";
  evidenceNotice?: string | null;
  isStreaming?: boolean;
  statusText?: string | null;
  metrics?: {
    ttfbMs?: number | null;
    totalMs?: number | null;
    deltaChunks?: number;
    toolCalls?: number;
  };
};

type ToolInfo = {
  name: string;
  description: string;
};

type StreamEvent =
  | { event: "start"; req_id?: string }
  | { event: "delta"; text: string }
  | { event: "tool_start"; name: string; input: Record<string, unknown> }
  | { event: "tool_result"; trace: ToolTrace }
  | {
      event: "done";
      output_text: string;
      tool_traces: ToolTrace[];
      source_quality?: "high" | "medium" | "low" | "none";
      evidence_notice?: string | null;
    };

const API_URL = process.env.NEXT_PUBLIC_API_URL;

function renderInlineMarkdown(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g;
  let lastIndex = 0;

  for (const match of text.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > lastIndex) {
      parts.push(text.slice(lastIndex, index));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(
        <strong key={`${index}-bold`} className="font-semibold text-slate-900">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(
        <code key={`${index}-code`} className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[12px] text-slate-800">
          {token.slice(1, -1)}
        </code>
      );
    } else {
      const linkMatch = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (linkMatch) {
        parts.push(
          <a
            key={`${index}-link`}
            href={linkMatch[2]}
            target="_blank"
            rel="noreferrer"
            className="text-sky-700 underline decoration-sky-300 underline-offset-2 hover:text-sky-800"
          >
            {linkMatch[1]}
          </a>
        );
      } else {
        parts.push(token);
      }
    }
    lastIndex = index + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

function parseTableCells(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim())
    .filter((cell) => cell.length > 0);
}

function isTableSeparator(line: string): boolean {
  const normalized = line.trim().replace(/\|/g, "").replace(/\s/g, "");
  return normalized.length > 0 && /^[-:]+$/.test(normalized);
}

function renderAssistantText(text: string) {
  const lines = text.split("\n");
  const nodes: JSX.Element[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i].trimEnd();
    if (!line.trim()) {
      i += 1;
      continue;
    }

    if (/^###\s+/.test(line)) {
      nodes.push(
        <h3 key={`h3-${i}`} className="mt-1 text-sm font-semibold text-slate-900">
          {renderInlineMarkdown(line.replace(/^###\s+/, ""))}
        </h3>
      );
      i += 1;
      continue;
    }

    if (/^##\s+/.test(line)) {
      nodes.push(
        <h2 key={`h2-${i}`} className="mt-1 text-base font-semibold text-slate-900">
          {renderInlineMarkdown(line.replace(/^##\s+/, ""))}
        </h2>
      );
      i += 1;
      continue;
    }

    if (/^#\s+/.test(line)) {
      nodes.push(
        <h1 key={`h1-${i}`} className="mt-1 text-lg font-semibold text-slate-900">
          {renderInlineMarkdown(line.replace(/^#\s+/, ""))}
        </h1>
      );
      i += 1;
      continue;
    }

    if (/^-\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^-\s+/.test(lines[i].trimEnd())) {
        items.push(lines[i].trimEnd().replace(/^-\s+/, ""));
        i += 1;
      }
      nodes.push(
        <ul key={`ul-${i}`} className="list-disc space-y-1 pl-5 text-sm text-slate-800">
          {items.map((item, idx) => (
            <li key={`li-${i}-${idx}`}>{renderInlineMarkdown(item)}</li>
          ))}
        </ul>
      );
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = parseTableCells(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].includes("|")) {
        const row = parseTableCells(lines[i]);
        if (row.length > 0) {
          rows.push(row);
        }
        i += 1;
      }

      if (headers.length > 0 && rows.length > 0) {
        nodes.push(
          <div key={`tbl-${i}`} className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
            <table className="min-w-full text-left text-sm">
              <thead className="bg-slate-50">
                <tr>
                  {headers.map((header, idx) => (
                    <th key={`th-${i}-${idx}`} className="px-3 py-2 font-semibold text-slate-700">
                      {renderInlineMarkdown(header)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, rowIdx) => (
                  <tr key={`tr-${i}-${rowIdx}`} className="border-t border-slate-200">
                    {row.map((cell, cellIdx) => (
                      <td key={`td-${i}-${rowIdx}-${cellIdx}`} className="px-3 py-2 text-slate-700">
                        {renderInlineMarkdown(cell)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
        continue;
      }
    }

    if (/^---+$/.test(line.trim())) {
      nodes.push(<hr key={`hr-${i}`} className="my-2 border-slate-200" />);
      i += 1;
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trimEnd())) {
        quoteLines.push(lines[i].trimEnd().replace(/^>\s?/, ""));
        i += 1;
      }
      nodes.push(
        <blockquote
          key={`q-${i}`}
          className="rounded-r-lg border-l-4 border-slate-300 bg-slate-50 px-3 py-2 text-sm text-slate-700"
        >
          {quoteLines.map((quoteLine, idx) => (
            <p key={`q-${i}-${idx}`} className={idx === 0 ? "" : "mt-1"}>
              {renderInlineMarkdown(quoteLine)}
            </p>
          ))}
        </blockquote>
      );
      continue;
    }

    nodes.push(
      <p key={`p-${i}`} className="whitespace-pre-wrap break-words text-sm leading-6 text-slate-800">
        {renderInlineMarkdown(line)}
      </p>
    );
    i += 1;
  }

  return <div className="space-y-2">{nodes}</div>;
}

export default function Home() {
  const quickPrompts = [
    "Show Google campaign performance for last_7_days.",
    "Get CRM pipeline summary and identify bottlenecks.",
    "Create a friendly SMS outreach draft for absentee-owner leads.",
    "Pause campaign g-102 and explain expected impact.",
  ];

  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: "assistant",
      text:
        "Welcome to Marco.\n\nAsk anything and I will use MCP tools for grounded responses. " +
        "I can help with campaign analytics, CRM pipeline review, seller targeting, and outreach drafting.",
    },
  ]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [availableTools, setAvailableTools] = useState<ToolInfo[]>([]);
  const [toolLoadError, setToolLoadError] = useState<string | null>(
    API_URL ? null : "NEXT_PUBLIC_API_URL is not set"
  );
  const [showScrollToBottom, setShowScrollToBottom] = useState(false);
  const scrollAreaRef = useRef<HTMLDivElement | null>(null);
  const activeStreamAbortRef = useRef<AbortController | null>(null);
  const deltaFlushFrameRef = useRef<number | null>(null);

  const canSend = useMemo(() => input.trim().length > 0 && !isLoading, [input, isLoading]);

  useEffect(() => {
    const element = scrollAreaRef.current;
    if (!element) {
      return;
    }

    const threshold = 120;
    const onScroll = () => {
      const distanceFromBottom = element.scrollHeight - element.scrollTop - element.clientHeight;
      setShowScrollToBottom(distanceFromBottom > threshold);
    };

    onScroll();
    element.addEventListener("scroll", onScroll);
    return () => element.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    const element = scrollAreaRef.current;
    if (!element) {
      return;
    }
    if (showScrollToBottom) {
      return;
    }
    element.scrollTo({
      top: element.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, isLoading, showScrollToBottom]);

  const scrollToBottom = () => {
    const element = scrollAreaRef.current;
    if (!element) {
      return;
    }
    element.scrollTo({
      top: element.scrollHeight,
      behavior: "smooth",
    });
  };

  const forceScrollToBottom = () => {
    setShowScrollToBottom(false);
    const element = scrollAreaRef.current;
    if (!element) {
      return;
    }
    element.scrollTo({
      top: element.scrollHeight,
      behavior: "auto",
    });
    requestAnimationFrame(() => {
      const next = scrollAreaRef.current;
      if (!next) {
        return;
      }
      next.scrollTo({
        top: next.scrollHeight,
        behavior: "smooth",
      });
    });
  };

  useEffect(() => {
    if (!API_URL) {
      return;
    }
    const loadTools = async () => {
      try {
        const response = await fetch(`${API_URL}/api/tools`);
        if (!response.ok) {
          throw new Error(`Tools request failed with ${response.status}`);
        }
        const payload = (await response.json()) as { tools?: ToolInfo[] };
        setAvailableTools(payload.tools ?? []);
      } catch (error) {
        const message = error instanceof Error ? error.message : "Unable to load tools";
        setToolLoadError(message);
      }
    };
    void loadTools();
  }, []);

  useEffect(() => {
    return () => {
      activeStreamAbortRef.current?.abort();
      activeStreamAbortRef.current = null;
      if (deltaFlushFrameRef.current !== null) {
        cancelAnimationFrame(deltaFlushFrameRef.current);
        deltaFlushFrameRef.current = null;
      }
    };
  }, []);

  const onStopGeneration = () => {
    if (!activeStreamAbortRef.current) {
      return;
    }
    activeStreamAbortRef.current.abort();
    activeStreamAbortRef.current = null;
    setMessages((prev) =>
      prev.map((messageItem) =>
        messageItem.role === "assistant" && messageItem.isStreaming
          ? { ...messageItem, isStreaming: false, statusText: "Stopped by user." }
          : messageItem
      )
    );
    setIsLoading(false);
  };

  const onSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canSend) {
      return;
    }
    if (!API_URL) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: "Configuration error: NEXT_PUBLIC_API_URL is not set." },
      ]);
      return;
    }

    const message = input.trim();
    setInput("");
    setMessages((prev) => [
      ...prev,
      { role: "user", text: message },
      {
        role: "assistant",
        text: "",
        traces: [],
        sourceQuality: "high",
        evidenceNotice: null,
        isStreaming: true,
        statusText: "Marco is thinking...",
        metrics: {
          ttfbMs: null,
          totalMs: null,
          deltaChunks: 0,
          toolCalls: 0,
        },
      },
    ]);
    setIsLoading(true);
    forceScrollToBottom();
    const abortController = new AbortController();
    activeStreamAbortRef.current = abortController;
    const streamStartedAt = performance.now();
    let firstDeltaAt: number | null = null;
    let deltaChunks = 0;
    let toolCalls = 0;
    let pendingDeltaText = "";
    let pendingDeltaChunkCount = 0;
    let flushScheduled = false;

    try {
      const response = await fetch(`${API_URL}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
        signal: abortController.signal,
      });
      if (!response.ok) {
        throw new Error(`Request failed with ${response.status}`);
      }
      if (!response.body) {
        throw new Error("Streaming response body is missing");
      }

      const decoder = new TextDecoder();
      const reader = response.body.getReader();
      let buffer = "";

      const updateStreamingAssistant = (updater: (message: ChatMessage) => ChatMessage) => {
        setMessages((prev) => {
          const next = [...prev];
          for (let index = next.length - 1; index >= 0; index -= 1) {
            if (next[index].role === "assistant" && next[index].isStreaming) {
              next[index] = updater(next[index]);
              return next;
            }
          }
          return prev;
        });
      };

      const flushPendingDelta = () => {
        if (!pendingDeltaText) {
          return;
        }
        const chunk = pendingDeltaText;
        const mergedChunks = pendingDeltaChunkCount;
        pendingDeltaText = "";
        pendingDeltaChunkCount = 0;
        updateStreamingAssistant((assistantMessage) => ({
          ...assistantMessage,
          text: `${assistantMessage.text}${chunk}`,
          statusText: "Streaming response...",
          metrics: {
            ...(assistantMessage.metrics ?? {}),
            deltaChunks: mergedChunks,
          },
        }));
      };

      const scheduleDeltaFlush = () => {
        if (flushScheduled) {
          return;
        }
        flushScheduled = true;
        deltaFlushFrameRef.current = requestAnimationFrame(() => {
          flushScheduled = false;
          deltaFlushFrameRef.current = null;
          flushPendingDelta();
        });
      };

      const handleEvent = (streamEvent: StreamEvent) => {
        if (streamEvent.event === "start") {
          updateStreamingAssistant((assistantMessage) => ({
            ...assistantMessage,
            statusText: "Model connected. Preparing tool context...",
          }));
          return;
        }

        if (streamEvent.event === "delta") {
          deltaChunks += 1;
          if (firstDeltaAt === null) {
            firstDeltaAt = performance.now();
          }
          pendingDeltaText += streamEvent.text;
          pendingDeltaChunkCount = deltaChunks;
          scheduleDeltaFlush();
          return;
        }

        if (streamEvent.event === "tool_start") {
          toolCalls += 1;
          updateStreamingAssistant((assistantMessage) => ({
            ...assistantMessage,
            statusText: `Running tool: ${streamEvent.name}`,
            metrics: {
              ...(assistantMessage.metrics ?? {}),
              toolCalls,
            },
          }));
          return;
        }

        if (streamEvent.event === "tool_result") {
          updateStreamingAssistant((assistantMessage) => ({
            ...assistantMessage,
            traces: [...(assistantMessage.traces ?? []), streamEvent.trace],
            statusText: `Tool completed: ${streamEvent.trace.name}`,
          }));
          return;
        }

        if (streamEvent.event === "done") {
          flushPendingDelta();
          const streamFinishedAt = performance.now();
          const ttfbMs = firstDeltaAt === null ? null : Math.max(0, Math.round(firstDeltaAt - streamStartedAt));
          const totalMs = Math.max(0, Math.round(streamFinishedAt - streamStartedAt));
          updateStreamingAssistant((assistantMessage) => ({
            ...assistantMessage,
            text: streamEvent.output_text || assistantMessage.text || "No response text was generated.",
            traces: streamEvent.tool_traces ?? assistantMessage.traces ?? [],
            sourceQuality: streamEvent.source_quality ?? "high",
            evidenceNotice: streamEvent.evidence_notice ?? null,
            isStreaming: false,
            statusText: null,
            metrics: {
              ttfbMs,
              totalMs,
              deltaChunks,
              toolCalls,
            },
          }));
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) {
            continue;
          }
          try {
            const streamEvent = JSON.parse(trimmed) as StreamEvent;
            handleEvent(streamEvent);
          } catch {
            // Ignore malformed chunk to keep stream resilient.
          }
        }
      }

      if (buffer.trim()) {
        try {
          const finalEvent = JSON.parse(buffer.trim()) as StreamEvent;
          handleEvent(finalEvent);
        } catch {
          // Ignore trailing malformed chunk.
        }
      }
    } catch (error) {
      if (deltaFlushFrameRef.current !== null) {
        cancelAnimationFrame(deltaFlushFrameRef.current);
        deltaFlushFrameRef.current = null;
      }
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      const text = error instanceof Error ? error.message : "Unexpected error";
      setMessages((prev) => [
        ...prev.filter((messageItem, idx, arr) => !(idx === arr.length - 1 && messageItem.role === "assistant" && messageItem.isStreaming)),
        { role: "assistant", text: `Request failed: ${text}. Check backend URL and API key.` },
      ]);
    } finally {
      if (deltaFlushFrameRef.current !== null) {
        cancelAnimationFrame(deltaFlushFrameRef.current);
        deltaFlushFrameRef.current = null;
      }
      activeStreamAbortRef.current = null;
      setMessages((prev) =>
        prev.map((messageItem) =>
          messageItem.role === "assistant" && messageItem.isStreaming
            ? { ...messageItem, isStreaming: false, statusText: null }
            : messageItem
        )
      );
      setIsLoading(false);
      forceScrollToBottom();
    }
  };

  const onInputKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (canSend) {
        void onSubmit(event as unknown as FormEvent<HTMLFormElement>);
      }
    }
  };

  return (
    <div className="relative isolate min-h-screen overflow-hidden bg-slate-100">
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_top,_#dbeafe_0,_#f8fafc_45%,_#f8fafc_100%)]" />
      <div className="pointer-events-none absolute -top-24 left-1/3 h-72 w-72 rounded-full bg-violet-200/40 blur-3xl" />
      <div className="pointer-events-none absolute right-10 top-16 h-64 w-64 rounded-full bg-cyan-200/40 blur-3xl" />

      <div className="relative mx-auto flex h-screen w-full max-w-7xl gap-3 overflow-x-hidden px-3 py-4 sm:gap-4 sm:px-6">
        <aside className="hidden min-h-0 min-w-0 shrink-0 xl:flex xl:w-64 xl:flex-col 2xl:w-72">
          <div className="flex h-full min-h-0 flex-col overflow-hidden rounded-2xl border border-white/70 bg-white/75 p-4 text-xs shadow-[0_8px_25px_rgba(15,23,42,0.08)] backdrop-blur-xl">
            <h1 className="text-base font-semibold text-slate-900">Marco MCP Assistant</h1>
            <p className="mt-1 text-[12px] leading-5 text-slate-600">
              Tool-augmented chat. Enter to send, Shift+Enter for newline.
            </p>

            <div className="mt-4 min-h-0">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Live MCP Tools</p>
              <div className="mt-2 flex max-h-[55vh] flex-wrap gap-1.5 overflow-y-auto pr-1">
                {availableTools.map((tool) => (
                  <span
                    key={tool.name}
                    title={tool.description}
                    className="rounded-full border border-slate-200 bg-white px-2 py-0.5 font-medium text-slate-700"
                  >
                    {tool.name}
                  </span>
                ))}
                {toolLoadError && (
                  <span className="rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 font-medium text-amber-700">
                    Tool list unavailable
                  </span>
                )}
              </div>
            </div>

            <div className="mt-4 flex min-h-0 flex-1 flex-col border-t border-slate-200 pt-3">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Quick Prompts</p>
              <div className="mt-2 min-h-0 flex-1 space-y-2 overflow-y-auto pr-1">
                {quickPrompts.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => setInput(prompt)}
                    className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-left text-[11px] text-slate-600 transition hover:border-slate-300 hover:text-slate-800"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </aside>

        <main className="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-3xl border border-white/60 bg-white/80 shadow-[0_20px_60px_rgba(15,23,42,0.12)] backdrop-blur-xl">
          <div className="shrink-0 border-b border-slate-200 bg-white/80 px-4 py-3 text-xs text-slate-500 xl:hidden">
            <span className="font-semibold text-slate-700">Marco MCP Assistant</span>
            <span className="ml-2">Enter to send · Shift+Enter for newline</span>
          </div>

          <section ref={scrollAreaRef} className="flex-1 space-y-6 overflow-x-hidden overflow-y-auto px-3 py-4 sm:px-8 sm:py-5">
            {messages.map((message, index) => (
              <article
                key={`${message.role}-${index}`}
                className={`flex min-w-0 gap-2 sm:gap-3 ${message.role === "user" ? "justify-end" : "justify-start"}`}
              >
                {message.role === "assistant" && (
                  <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white">
                    M
                  </div>
                )}

                <div
                  className={`min-w-0 max-w-[88%] rounded-2xl px-3 py-2.5 shadow-sm sm:max-w-[85%] sm:px-4 sm:py-3 ${
                    message.role === "user"
                      ? "bg-gradient-to-br from-slate-900 to-slate-700 text-zinc-50"
                      : "border border-slate-200 bg-white text-slate-900"
                  }`}
                >
                  {message.role === "assistant" && message.evidenceNotice && (
                    <div
                      className={`mb-3 rounded-xl border px-3 py-2 text-xs ${
                        message.sourceQuality === "low"
                          ? "border-amber-200 bg-amber-50 text-amber-800"
                          : "border-sky-200 bg-sky-50 text-sky-800"
                      }`}
                    >
                      {message.evidenceNotice}
                    </div>
                  )}
                  {message.role === "assistant" ? (
                    message.isStreaming ? (
                      <p className="whitespace-pre-wrap break-words text-sm leading-6 text-slate-800">
                        {message.text}
                        <span className="ml-0.5 inline-block h-4 w-[2px] translate-y-[2px] animate-pulse rounded-sm bg-slate-500" />
                      </p>
                    ) : (
                      renderAssistantText(message.text)
                    )
                  ) : (
                    <p className="whitespace-pre-wrap break-words text-sm leading-6">{renderInlineMarkdown(message.text)}</p>
                  )}
                  {message.role === "assistant" && message.isStreaming && message.statusText && (
                    <div className="mt-3 flex items-center gap-2 text-xs text-slate-500">
                      <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-500" />
                      <span>{message.statusText}</span>
                    </div>
                  )}
                  {message.role === "assistant" && message.metrics && !message.isStreaming && (
                    <div className="mt-3 flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                      <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5">
                        TTFB: {message.metrics.ttfbMs ?? "-"} ms
                      </span>
                      <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5">
                        Total: {message.metrics.totalMs ?? "-"} ms
                      </span>
                      <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5">
                        Chunks: {message.metrics.deltaChunks ?? 0}
                      </span>
                      <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5">
                        Tools: {message.metrics.toolCalls ?? 0}
                      </span>
                    </div>
                  )}

                  {message.traces && message.traces.length > 0 && (
                    <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/70 p-3">
                      <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                        Tool Activity ({message.traces.length})
                      </p>
                      <div className="mt-2 space-y-2">
                        {message.traces.map((trace, traceIndex) => (
                          <div key={`${trace.name}-${traceIndex}`} className="rounded-lg border border-slate-200 bg-white p-2 text-xs">
                            <div className="flex items-center justify-between gap-2">
                              <p className="font-semibold text-slate-800">{trace.name}</p>
                            </div>
                            <p className="mt-1 break-words text-slate-600">
                              Input: <span className="font-mono">{JSON.stringify(trace.input)}</span>
                            </p>
                            <details className="mt-1 rounded bg-slate-50 p-2">
                              <summary className="cursor-pointer text-[11px] font-semibold text-slate-600">
                                View tool result
                              </summary>
                              <pre className="mt-2 overflow-x-auto whitespace-pre-wrap text-slate-700">
                                {trace.result}
                              </pre>
                            </details>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {message.role === "user" && (
                  <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-200 text-xs font-semibold text-slate-700">
                    You
                  </div>
                )}
              </article>
            ))}

            {isLoading && !messages.some((messageItem) => messageItem.role === "assistant" && messageItem.isStreaming) && (
              <article className="flex gap-3">
                <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white">
                  M
                </div>
                <div className="flex items-center gap-2 rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-600 shadow-sm">
                  <span className="h-2 w-2 animate-bounce rounded-full bg-sky-500 [animation-delay:-0.3s]" />
                  <span className="h-2 w-2 animate-bounce rounded-full bg-sky-500 [animation-delay:-0.15s]" />
                  <span className="h-2 w-2 animate-bounce rounded-full bg-sky-500" />
                  <span className="ml-1">Marco is thinking and calling tools...</span>
                </div>
              </article>
            )}
          </section>

          <div className="hidden shrink-0 border-t border-slate-200 bg-white/85 px-4 pb-2 pt-3 sm:block sm:px-6 xl:hidden">
            <div className="mb-2 flex gap-2 overflow-x-auto pb-1">
              {quickPrompts.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => setInput(prompt)}
                  className="shrink-0 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-600 transition hover:border-slate-300 hover:text-slate-800"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>

          <form onSubmit={onSubmit} className="sticky bottom-0 z-10 shrink-0 border-t border-slate-200 bg-white/95 px-4 py-4 sm:px-6">
            <div className="relative rounded-2xl border border-slate-300 bg-white px-3 py-3 shadow-sm focus-within:border-sky-300 focus-within:ring-2 focus-within:ring-sky-200">
              <button
                type="button"
                onClick={scrollToBottom}
                aria-label="Scroll to latest message"
                className={`absolute -top-5 left-1/2 z-20 flex h-9 w-9 -translate-x-1/2 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-700 shadow-lg transition-all duration-200 hover:bg-slate-50 ${
                  showScrollToBottom ? "pointer-events-auto opacity-100" : "pointer-events-none opacity-0"
                }`}
              >
                ↓
              </button>
              <textarea
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={onInputKeyDown}
                rows={3}
                placeholder="Message Marco..."
                className="min-h-[72px] w-full resize-y bg-transparent text-sm text-slate-900 caret-slate-900 placeholder:text-slate-400 outline-none"
              />
              <div className="mt-2 flex items-center justify-between">
                <p className="text-xs text-slate-500">Enter to send · Shift+Enter for newline</p>
                <div className="flex items-center gap-2">
                  {isLoading && (
                    <button
                      type="button"
                      onClick={onStopGeneration}
                      className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-sm font-medium text-rose-700 transition hover:bg-rose-100"
                    >
                      Stop
                    </button>
                  )}
                  <button
                    type="submit"
                    disabled={!canSend}
                    className="rounded-xl bg-gradient-to-r from-slate-900 to-slate-700 px-5 py-2 text-sm font-medium text-zinc-50 shadow-sm transition hover:from-slate-800 hover:to-slate-600 disabled:cursor-not-allowed disabled:from-slate-400 disabled:to-slate-400"
                  >
                    Send
                  </button>
                </div>
              </div>
            </div>
          </form>
        </main>
      </div>
    </div>
  );
}
