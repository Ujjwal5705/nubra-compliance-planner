"""Typed request and response objects. A copy of the service contract, not an import of server code."""

from pydantic import BaseModel, Field


class PlanRequest(BaseModel):
    scenario: str
    max_cost_usd: float | None = Field(default=None, gt=0)


class Citation(BaseModel):
    document: str
    page: int | None  # None for Word documents, which have no pages
    quote: str


class PlanStep(BaseModel):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class StepModel(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[StepModel]


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    usage: Usage
