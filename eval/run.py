"""python -m eval.run [--eval eval/scenarios.jsonl] [--judge MODEL_ID] -> reports/eval.csv

Runs every scenario through the real pipeline (models from config/selected.yaml), scores it, and
writes one row per scenario plus a summary. Full answers go next to the report, e.g. reports/eval_answers.jsonl.
"""

import argparse
import asyncio
import csv
import json
import logging
import statistics
from pathlib import Path

from dotenv import load_dotenv

from app.errors import PlannerError, TotalBudgetExceeded
from app.pipeline.orchestrator import Planner
from app.settings import load_settings
from eval.scoring import score

log = logging.getLogger("eval")


def load_scenarios(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pick_judge(planner: Planner, wanted: str | None) -> str:
    """Default judge: the priciest configured model with a key, a proxy for the strongest."""
    if wanted:
        if wanted not in planner.gateway.models:
            raise SystemExit(f"Judge model '{wanted}' is not in models.yaml")
        return wanted
    usable = [m for m in planner.gateway.models.values() if m.has_key()]
    if not usable:
        raise SystemExit("No model has its API key set. See .env.example")
    return max(usable, key=lambda m: m.blended_price).id


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def failed(sc: dict, stage: str, e: PlannerError) -> dict:
    return {"id": sc["id"], "error": f"{stage} {e.type}: {e}", "accuracy": 0.0, "hallucination_rate": 0.0,
            "quality": 0.0, "cost_usd": 0.0, "latency_ms": 0}


async def run_one(planner: Planner, judge: str, sc: dict, overrides: dict | None) -> dict:
    try:
        answer = await planner.run(sc["scenario"], overrides=overrides)
    except TotalBudgetExceeded:
        raise  # the search budget is gone, stop the whole run.
    # A per-request cap refusal falls through: this combination cannot answer within the cap.
    except PlannerError as e:
        return failed(sc, "pipeline", e)
    debug = answer.pop("_debug")
    try:
        s = await score(planner, judge, sc, answer)
    except TotalBudgetExceeded:
        raise
    except PlannerError as e:
        return failed(sc, "judge", e)
    expected_docs = {c["document"] for p in sc["must_include"] for c in p.get("citations", [])}
    retrieved = {src.rsplit(" p", 1)[0] for src in debug["sources"]}
    return {
        "id": sc["id"], "error": "", **{k: s[k] for k in ("accuracy", "hallucination_rate", "quality", "claims",
                                                       "unsupported_claims", "judge_cost_usd")},
        "cost_usd": answer["usage"]["cost_usd"], "latency_ms": answer["usage"]["latency_ms"],
        "retrieval_recall": len(expected_docs & retrieved) / len(expected_docs) if expected_docs else 1.0,
        "draft_quotes_not_found": debug["verify"]["not_found"] + debug["verify"]["bad_source"],
        "verify_rejected": debug["verify"]["unsupported"],
        "models": json.dumps(answer["usage"]["models"]),
        "_answer": answer, "_points": s["points"], "_debug": {k: debug[k] for k in ("queries", "sources", "verify")},
    }


async def evaluate(planner: Planner, scenarios: list[dict], judge: str, overrides: dict | None = None,
                   concurrency: int = 4) -> dict:
    sem = asyncio.Semaphore(concurrency)

    async def guarded(sc):
        async with sem:
            return await run_one(planner, judge, sc, overrides)

    tasks = [asyncio.create_task(guarded(sc)) for sc in scenarios]
    try:
        rows = await asyncio.gather(*tasks)
    except BaseException:
        # One task hit the total budget: stop the others before the caller closes the HTTP client.
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    ok = [r for r in rows if not r["error"]]
    lat = [r["latency_ms"] for r in ok]
    mean = lambda k: statistics.fmean(r[k] for r in rows) if rows else 0.0  # noqa: E731
    return {
        "rows": rows,
        "accuracy": mean("accuracy"),
        "hallucination_rate": statistics.fmean(r["hallucination_rate"] for r in ok) if ok else float("nan"),
        "quality": mean("quality"),
        "cost_per_answer_usd": statistics.fmean(r["cost_usd"] for r in ok) if ok else 0.0,
        "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95),
        "errors": len(rows) - len(ok),
        "retrieval_recall": statistics.fmean(r["retrieval_recall"] for r in ok) if ok else 0.0,
        "draft_quotes_not_found": sum(r["draft_quotes_not_found"] for r in ok),
        "verify_rejected": sum(r["verify_rejected"] for r in ok),
    }


def write_report(result: dict, judge: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "quality", "accuracy", "hallucination_rate", "claims", "unsupported_claims", "cost_usd",
            "latency_ms", "retrieval_recall", "draft_quotes_not_found", "verify_rejected", "models", "error"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in result["rows"]:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
        w.writerow({"id": "SUMMARY", "quality": round(result["quality"], 4), "accuracy": round(result["accuracy"], 4),
                    "hallucination_rate": round(result["hallucination_rate"], 4),
                    "cost_usd": round(result["cost_per_answer_usd"], 6), "latency_ms": f"p50={result['p50_ms']} p95={result['p95_ms']}",
                    "error": f"errors={result['errors']} judge={judge}"})
    with open(out.with_name(f"{out.stem}_answers.jsonl"), "w", encoding="utf-8") as f:  # one per report, never shared
        for r in result["rows"]:
            f.write(json.dumps({"id": r["id"], "answer": r.get("_answer"), "points": r.get("_points"),
                                "debug": r.get("_debug"), "error": r["error"]}, ensure_ascii=False) + "\n")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="eval/scenarios.jsonl", type=Path)
    ap.add_argument("--out", default="reports/eval.csv", type=Path)
    ap.add_argument("--judge", help="model id from models.yaml (default: priciest with a key)")
    ap.add_argument("--only", help="comma-separated scenario ids")
    ap.add_argument("--held-out", action="store_true", help="run only held-out scenarios")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    planner = Planner.from_settings(load_settings())
    scenarios = load_scenarios(args.eval)
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in args.only.split(",")]
    if args.held_out:
        scenarios = [s for s in scenarios if s.get("held_out")]
    judge = pick_judge(planner, args.judge)
    result = await evaluate(planner, scenarios, judge, concurrency=args.concurrency)
    write_report(result, judge, args.out)
    print(f"scenarios={len(scenarios)} judge={judge} quality={result['quality']:.3f} accuracy={result['accuracy']:.3f} "
          f"hallucination_rate={result['hallucination_rate']:.3f} cost_per_answer=${result['cost_per_answer_usd']:.5f} "
          f"p50={result['p50_ms']}ms p95={result['p95_ms']}ms errors={result['errors']} -> {args.out}")
    await planner.gateway.aclose()


if __name__ == "__main__":
    asyncio.run(main())
