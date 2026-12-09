"""How an answer is scored. One fixed judge model is used for every comparison.

accuracy           Share of must_include points the answer covers in the right section (a point may
                   list two sections when it answers a factual yes/no question). A covered point
                   scores 1 if the answer also cites an expected document within +-1 page (or the point
                   expects no citation), else 0.5. Each must_not_include statement the answer makes and
                   each citation of a must_not_cite (superseded) document costs one point.
hallucination_rate Share of plan / not_allowed items with no supporting citation: re-checked on the FINAL
                   answer, independent of the pipeline's own verifier. A citation supports an item only if
                   code finds the quote on the cited page AND the judge says it supports the claim.
quality            accuracy x (1 - hallucination_rate). This is what --min-quality is compared against.
"""

import json

from app.gateway.cost import RequestBudget
from app.pipeline.common import parse_json
from app.pipeline.verify import find_quote, judge_support, normalize

JUDGE_PROMPT = """You grade an answer from a compliance planning system against expected key points.
For each point, decide if the answer states it (same meaning, wording may differ) and in which section:
"plan", "not_allowed" or "open_questions". For each forbidden statement, decide if the answer asserts it.
Return JSON only: {"points": [{"id": 1, "covered": true, "section": "plan"}], "forbidden": [{"id": 1, "asserted": false}]}"""


def sections(point: dict) -> list[str]:
    """A factual yes/no point may sit in plan or not_allowed, so a point can list several."""
    s = point["section"]
    return s if isinstance(s, list) else [s]


def answer_text(answer: dict) -> str:
    parts = []
    for p in answer.get("plan", []):
        parts.append(f"[plan] {p['step']} Why: {p['why']}")
    for n in answer.get("not_allowed", []):
        parts.append(f"[not_allowed] {n['what']} Alternative: {n['alternative']}")
    for q in answer.get("open_questions", []):
        parts.append(f"[open_questions] {q['question']} Why unclear: {q['why_unclear']}")
    return "\n".join(parts)


def cited(answer: dict) -> list[tuple[str, int | None]]:
    return [(c["document"], c["page"]) for sec in ("plan", "not_allowed") for it in answer.get(sec, [])
            for c in it["citations"]]


def citation_hit(expected: list[dict], answer_cites: list) -> bool:
    if not expected:
        return True
    for e in expected:
        for doc, page in answer_cites:
            if doc == e["document"] and (page is None or e["page"] is None or abs(page - e["page"]) <= 1):
                return True
    return False


async def judge_points(ctx, judge: str, scenario: dict, answer: dict) -> dict:
    points = "\n".join(f"{i}. [{' or '.join(sections(p))}] {p['point']}" for i, p in enumerate(scenario["must_include"], 1))
    forbidden = "\n".join(f"{i}. {s}" for i, s in enumerate(scenario["must_not_include"], 1)) or "(none)"
    user = f"Scenario: {scenario['scenario']}\n\nAnswer:\n{answer_text(answer)}\n\nExpected points:\n{points}" \
           f"\n\nForbidden statements:\n{forbidden}"
    text = await ctx.gateway.complete(ctx.budget, "judge", [{"role": "system", "content": JUDGE_PROMPT},
                                                             {"role": "user", "content": user}],
                                      800, override=judge)
    try:
        return parse_json(text)
    except ValueError:
        return {"points": [], "forbidden": []}  # scored as nothing covered: a broken judge never inflates scores


def accuracy(scenario: dict, answer: dict, verdict: dict) -> tuple[float, list[dict]]:
    by_id = {int(p.get("id", 0)): p for p in verdict.get("points", []) if isinstance(p, dict)}
    cites = cited(answer)
    detail, total = [], 0.0
    for i, p in enumerate(scenario["must_include"], 1):
        v = by_id.get(i, {})
        covered = bool(v.get("covered")) and v.get("section") in sections(p)
        score = (1.0 if citation_hit(p.get("citations", []), cites) else 0.5) if covered else 0.0
        total += score
        detail.append({"point": p["point"], "covered": covered, "score": score})
    asserted = sum(1 for f in verdict.get("forbidden", []) if isinstance(f, dict) and f.get("asserted"))
    bad_cites = sum(1 for doc, _ in cites if doc in scenario.get("must_not_cite", []))
    n = len(scenario["must_include"]) or 1
    return max(0.0, (total - asserted - bad_cites) / n), detail


async def hallucination(ctx, judge: str, answer: dict, pages: dict, threshold: float) -> tuple[int, int]:
    """(unsupported claims, claims) for the final answer."""
    entries = []
    for section in ("plan", "not_allowed"):
        for item in answer.get(section, []):
            found = []
            for c in item["citations"]:
                text = pages.get((c["document"], c["page"]))
                span = find_quote(c["quote"], text, threshold) if text else None
                if span:
                    found.append({**c, "context": normalize(text)[max(span[0] - 300, 0): span[1] + 300]})
            entries.append({"section": section, "item": item, "citations": found})
    await judge_support(ctx, entries, step="judge", override=judge)
    bad = sum(1 for e in entries if not any(c.get("supported", True) for c in e["citations"]))
    return bad, len(entries)


async def score(planner, judge: str, scenario: dict, answer: dict) -> dict:
    """Judge calls use their own small budget so they never count as the answer's cost."""
    ctx = planner.new_context(max_cost_usd=1.0)
    ctx.budget = RequestBudget(cap=1.0)
    verdict = await judge_points(ctx, judge, scenario, answer)
    acc, detail = accuracy(scenario, answer, verdict)
    bad, claims = await hallucination(ctx, judge, answer, planner.index.pages, planner.cfg["verify"]["quote_match_threshold"])
    hall = bad / claims if claims else 0.0
    return {"accuracy": acc, "hallucination_rate": hall, "unsupported_claims": bad, "claims": claims,
            "quality": acc * (1 - hall), "points": detail, "judge_cost_usd": ctx.budget.spent,
            "judge_verdict": json.dumps(verdict)[:2000]}
