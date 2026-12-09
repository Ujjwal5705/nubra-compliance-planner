"""python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

Writes config/selected.yaml (model per step) and reports/optimize.csv (every combination tried).
Works with whatever models config/models.yaml lists: nothing here names a model.
"""

import argparse
import asyncio
import csv
import datetime as dt
import logging
from pathlib import Path

import yaml
from dotenv import load_dotenv

from app.gateway.cost import CostMeter
from app.pipeline.orchestrator import Planner
from app.settings import load_settings
from eval.run import load_scenarios, pick_judge
from optimize.search import search

COLUMNS = ["understand", "draft", "verify", "stage", "quality", "accuracy", "hallucination_rate",
           "cost_per_answer_usd", "p50_ms", "p95_ms", "scenarios_run", "errors", "retrieval_recall",
           "search_cost_usd", "passed"]


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, type=Path)
    ap.add_argument("--min-quality", type=float, default=0.8)
    ap.add_argument("--budget-usd", type=float, required=True, help="hard cap on everything the search spends")
    ap.add_argument("--sample", type=int, default=6, help="scenarios in the cheap screening run")
    ap.add_argument("--judge", help="fixed judge model id (default: priciest with a key)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--selected", type=Path, default=Path("config/selected.yaml"))
    ap.add_argument("--report", type=Path, default=Path("reports/optimize.csv"))
    args = ap.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    settings = load_settings()
    planner = Planner.from_settings(settings)
    planner.gateway.meter = CostMeter(args.budget_usd)
    planner.gateway.cache = {}
    steps = planner.cfg["steps"]
    judge = pick_judge(planner, args.judge)
    print(f"steps={steps} judge={judge} budget=${args.budget_usd} min_quality={args.min_quality}")

    res = await search(planner, load_scenarios(args.eval), steps, judge, args.min_quality,
                       sample_size=args.sample, concurrency=args.concurrency)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    cols = steps + [c for c in COLUMNS if c not in ("understand", "draft", "verify")]
    with open(args.report, "w", newline="", encoding="utf-8") as f:  # noqa: ASYNC230  search is over, nothing to block
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in res["tried"]:
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})

    best = res["best"]
    if best is None:
        raise SystemExit(f"Nothing could be evaluated ({res['stopped']}). selected.yaml left unchanged.")
    selected = {
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_quality": args.min_quality,
        "passed": res["passed"],
        "note": None if res["passed"] else f"No combination met the bar. Best effort. {res['stopped'] or ''}".strip(),
        "judge": judge,
        "steps": {s: best[s] for s in steps},
        "fallbacks": res["fallbacks"],
        "metrics": {k: round(best[k], 4) for k in ("quality", "accuracy", "hallucination_rate")}
                   | {"cost_per_answer_usd": round(best["cost_per_answer_usd"], 6), "p50_ms": best["p50_ms"],
                      "p95_ms": best["p95_ms"], "scenarios_run": best["scenarios_run"]},
        "search_cost_usd": round(planner.gateway.meter.spent, 4),
    }
    args.selected.write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
    print(f"{'PASSED' if res['passed'] else 'BEST EFFORT'}: {selected['steps']} -> {args.selected}, {args.report}")
    await planner.gateway.aclose()


if __name__ == "__main__":
    asyncio.run(main())
