from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)


class ToolTrace(BaseModel):
    name: str
    input: dict
    result: str


class ChatResponse(BaseModel):
    output_text: str
    tool_traces: list[ToolTrace]
    source_quality: str = "high"
    evidence_notice: str | None = None
