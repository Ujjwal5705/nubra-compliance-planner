"""Budgeted greedy search for the cheapest model per step that meets the quality bar.

1. Sort usable models by blended price. Start with the cheapest model on every step.
2. Screen the combination on a small fixed sample of scenarios. Only if it passes, run the full set.
3. If it fails, upgrade only the step that hurts most (diagnostics below) to the next pricier model.
4. Every call, judge included, goes through the gateway with TOTAL budget = --budget-usd, so the
   search stops cleanly when money runs out and writes the best result so far, marked as such.
5. Identical calls are cached, so changing the draft model does not pay for understand again.
"""

import random

from app.errors import TotalBudgetExceeded
from eval.run import evaluate

SAMPLE_SEED = 7


def weakest_steps(result: dict, steps: list[str]) -> list[str]:
    """Steps ordered by how much they seem to hurt quality.
    Hallucinations that survive verification point at verify, missed documents at understand
    (its queries drive retrieval), and everything else at draft."""
    order = []
    if result["hallucination_rate"] > 0.10:
        order.append("verify")
    if result["retrieval_recall"] < 0.80:
        order.append("understand")
    order.append("draft")
    order += ["understand", "verify"]
    return [s for s in dict.fromkeys(order) if s in steps] + [s for s in steps if s not in order]


def fallbacks(chosen: str, ranked: list[str]) -> list[str]:
    """Pricier models first (more capable), then cheaper ones."""
    i = ranked.index(chosen)
    return ranked[i + 1:] + ranked[:i][::-1]


async def search(planner, scenarios: list[dict], steps: list[str], judge: str, min_quality: float,
                 sample_size: int = 6, concurrency: int = 4, log=print) -> dict:
    ranked = [m.id for m in sorted((m for m in planner.gateway.models.values() if m.has_key()),
                                   key=lambda m: m.blended_price)]
    if not ranked:
        raise SystemExit("No model has its API key set")
    tuning = [s for s in scenarios if not s.get("held_out")] or scenarios
    sample = random.Random(SAMPLE_SEED).sample(tuning, min(sample_size, len(tuning)))
    meter = planner.gateway.meter
    tried, passing, stopped = [], [], None

    async def run(combo: dict, stage: str, scs: list[dict]) -> dict:
        r = await evaluate(planner, scs, judge, overrides=combo, concurrency=concurrency)
        row = {**combo, "stage": stage, "quality": r["quality"], "accuracy": r["accuracy"],
               "hallucination_rate": r["hallucination_rate"], "cost_per_answer_usd": r["cost_per_answer_usd"],
               "p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"], "scenarios_run": len(scs), "errors": r["errors"],
               "retrieval_recall": r["retrieval_recall"], "search_cost_usd": meter.spent,
               "passed": r["quality"] >= min_quality and stage != "sample"}
        tried.append(row)
        log(f"[{stage}] {combo} quality={r['quality']:.3f} hall={r['hallucination_rate']:.3f} "
            f"cost/answer=${r['cost_per_answer_usd']:.5f} spent=${meter.spent:.4f}")
        return {**r, "row": row}

    combo = {s: ranked[0] for s in steps}
    seen = set()
    changed = None  # the step upgraded last
    try:
        while (key := tuple(combo.values())) not in seen:
            seen.add(key)
            r = await run(dict(combo), "sample", sample)
            if changed and r["errors"] > len(sample) / 2:
                # Most calls failed right after this step changed: that model is broken for it
                # (bad id, unsupported field...). Skip it rather than blame another step.
                i = ranked.index(combo[changed])
                if i + 1 < len(ranked):
                    log(f"  {combo[changed]} errors on step '{changed}', skipping it")
                    combo[changed] = ranked[i + 1]
                    continue
            if r["quality"] >= min_quality:
                full = await run(dict(combo), "full", tuning)
                if full["quality"] >= min_quality:
                    passing.append(full["row"])
                    break
                r = full  # use the fuller diagnostics to pick the next upgrade
            for step in weakest_steps(r, steps):
                i = ranked.index(combo[step])
                if i + 1 < len(ranked):
                    combo[step] = ranked[i + 1]
                    changed = step
                    break
            else:
                stopped = "no further upgrades: every step already uses the priciest model"
                break
        # Baseline for the before/after cost story: the priciest model on every step.
        strongest = {s: ranked[-1] for s in steps}
        if tuple(strongest.values()) not in {tuple(t[s] for s in steps) for t in tried if t["stage"] == "full"}:
            await run(strongest, "baseline", tuning)
    except TotalBudgetExceeded as e:
        stopped = f"search budget exhausted: {e}"
        log(stopped)

    full_rows = [t for t in tried if t["stage"] != "sample"]
    if passing:
        best = min(passing, key=lambda t: (t["cost_per_answer_usd"], t["p95_ms"]))
    else:
        pool = full_rows or tried
        best = max(pool, key=lambda t: (t["quality"], -t["cost_per_answer_usd"])) if pool else None
    return {"tried": tried, "best": best, "passed": bool(passing), "stopped": stopped, "ranked": ranked,
            "fallbacks": {s: fallbacks(best[s], ranked) for s in steps} if best else {}}
