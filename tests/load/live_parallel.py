"""Fire N parallel real requests at a running service and report what happened. Costs real money.

pip install ./client
python tests/load/live_parallel.py --n 25 --url http://localhost:8000
"""

import argparse
import asyncio
import collections
import json
import statistics
import time
from pathlib import Path

from compliance_planner_client import AsyncPlannerClient, PlannerError


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--url", default="http://localhost:8000")
    args = ap.parse_args()
    scenarios = [json.loads(line)["scenario"] for line in Path("eval/scenarios.jsonl").read_text().splitlines()]

    async with AsyncPlannerClient(args.url, timeout=600, max_retries=0) as client:
        async def one(i):
            t = time.perf_counter()
            try:
                r = await client.plan(scenarios[i % len(scenarios)])
                return "ok", time.perf_counter() - t, r.usage.cost_usd, r.usage.models
            except PlannerError as e:
                return e.type or type(e).__name__, time.perf_counter() - t, 0.0, []

        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(i) for i in range(args.n)))
        wall = time.perf_counter() - t0

    lat = sorted(r[1] for r in results if r[0] == "ok")
    models = collections.Counter(f"{m.step}={m.model}" for r in results for m in r[3])
    print(f"requests={args.n} wall={wall:.1f}s outcomes={dict(collections.Counter(r[0] for r in results))}")
    if lat:
        print(f"latency p50={statistics.median(lat):.1f}s max={lat[-1]:.1f}s total_cost=${sum(r[2] for r in results):.4f}")
    print("models used:", dict(models))


if __name__ == "__main__":
    asyncio.run(main())
