"""Runs understand -> retrieve -> draft -> verify for one scenario and adds usage."""

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.gateway.cost import RequestBudget
from app.gateway.gateway import Gateway
from app.pipeline.draft import draft
from app.pipeline.retrieve import Index
from app.pipeline.understand import understand
from app.pipeline.verify import verify
from app.settings import Settings


@dataclass
class Context:
    gateway: Gateway
    budget: RequestBudget
    prompts_dir: Path
    max_tokens: dict
    verify_threshold: float
    as_of: object
    overrides: dict = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


class Planner:
    def __init__(self, settings: Settings, gateway: Gateway, index: Index):
        self.settings, self.gateway, self.index = settings, gateway, index
        self.cfg = yaml.safe_load(settings.pipeline_file.read_text(encoding="utf-8"))

    @classmethod
    def from_settings(cls, settings: Settings) -> "Planner":
        cfg = yaml.safe_load(settings.pipeline_file.read_text(encoding="utf-8"))
        index = Index(settings.index_dir, settings.supersession_file, cfg["retrieval"], settings.as_of_date)
        return cls(settings, Gateway.from_settings(settings), index)

    def new_context(self, max_cost_usd: float | None = None, overrides: dict | None = None) -> Context:
        cap = self.settings.per_request_cap_usd
        if max_cost_usd is not None:
            cap = min(cap, max_cost_usd)
        return Context(self.gateway, RequestBudget(cap=cap), self.settings.prompts_dir, self.cfg["max_output_tokens"],
                       self.cfg["verify"]["quote_match_threshold"], self.settings.as_of_date, overrides or {})

    async def run(self, scenario: str, max_cost_usd: float | None = None, overrides: dict | None = None,
                  ctx: Context | None = None) -> dict:
        """Returns the response dict. With debug info under "_debug" (stripped by the API)."""
        t0 = time.perf_counter()
        ctx = ctx or self.new_context(max_cost_usd, overrides)
        queries = await understand(ctx, scenario)
        # Search is CPU work (embeddings, reranker). In a thread it cannot stall other requests.
        chunks = await asyncio.to_thread(self.index.search, queries)
        drafted = await draft(ctx, scenario, chunks, self.index.doc_info)
        answer, report = await verify(ctx, drafted, chunks, self.index)
        b = ctx.budget
        models = {}
        for call in b.calls:
            if call["ok"]:
                models.setdefault(call["step"], call["model"])
        answer["usage"] = {
            "cost_usd": round(b.spent, 6),
            "input_tokens": b.input_tokens,
            "output_tokens": b.output_tokens,
            # Cache hits (optimize only) add the latency the original call took, so latency stays honest.
            "latency_ms": int((time.perf_counter() - t0) * 1000) + sum(c.get("latency_ms", 0) for c in b.calls if c.get("cached")),
            "models": [{"step": s, "model": m} for s, m in models.items()],
        }
        answer["_debug"] = {"request_id": ctx.request_id, "queries": queries, "draft": drafted, "verify": report,
                            "sources": [f"{c['document']} p{c['page']}" for c in chunks], "calls": b.calls}
        return answer
