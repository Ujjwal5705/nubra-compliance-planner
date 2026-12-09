"""Request and response shapes from section 4.4 of the assignment."""

from pydantic import BaseModel, Field, field_validator

MAX_SCENARIO_CHARS = 5000


class PlanRequest(BaseModel):
    scenario: str
    max_cost_usd: float | None = Field(default=None, gt=0)

    @field_validator("scenario")
    @classmethod
    def _scenario(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 10:
            raise ValueError("scenario must be at least 10 characters")
        if len(v) > MAX_SCENARIO_CHARS:
            raise ValueError(f"scenario must be at most {MAX_SCENARIO_CHARS} characters")
        return v


class Citation(BaseModel):
    document: str
    page: int | None  # None for Word files, which have no pages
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
