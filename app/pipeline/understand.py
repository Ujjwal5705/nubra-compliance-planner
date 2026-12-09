"""Step 1: a cheap model turns the scenario into search queries."""

import logging

from app.pipeline.common import parse_json, render

log = logging.getLogger(__name__)


async def understand(ctx, scenario: str) -> list[str]:
    text = await ctx.gateway.complete(
        ctx.budget, "understand", render(ctx.prompts_dir, "understand", scenario=scenario),
        ctx.max_tokens["understand"], override=ctx.overrides.get("understand"),
    )
    try:
        queries = [q for q in parse_json(text).get("queries", []) if isinstance(q, str) and q.strip()]
    except ValueError:
        # Retrieval still works on the scenario alone, so a bad reply here is not fatal.
        log.warning("understand step returned unusable JSON, searching with the scenario only")
        queries = []
    return [scenario] + queries[:8]
