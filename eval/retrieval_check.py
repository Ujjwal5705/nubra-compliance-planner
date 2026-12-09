"""Retrieval recall without any LLM call, to compare retrieval settings for free.

python -m eval.retrieval_check [--answers reports/eval_answers.jsonl] [--top-k 12 16] [--rerank]

For each scenario it searches with the queries saved in an eval answers file (the understand
step's real output) and reports the share of expected citations (document, page within +-1)
that reach the draft model. Word documents (no pages) match on the document alone.
"""

import argparse
import json
import statistics
from pathlib import Path

import yaml

from app.pipeline.retrieve import Index
from app.settings import load_settings


def hit(expected: dict, chunks: list[dict]) -> bool:
    return any(
        c["document"] == expected["document"]
        and (expected["page"] is None or c["page"] is None or abs(c["page"] - expected["page"]) <= 1)
        for c in chunks
    )


def recall(index: Index, scenarios: list[dict], queries: dict, top_k: int) -> dict:
    per = {}
    for s in scenarios:
        chunks = index.search(queries.get(s["id"], [s["scenario"]]), top_k=top_k)
        points = [p for p in s["must_include"] if p.get("citations")]
        per[s["id"]] = statistics.fmean(any(hit(c, chunks) for c in p["citations"]) for p in points) if points else 1.0
    return per


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="eval/scenarios.jsonl", type=Path)
    ap.add_argument("--answers", default="reports/eval_answers.jsonl", type=Path)
    ap.add_argument("--top-k", type=int, nargs="+", default=[12])
    ap.add_argument("--rerank", help="cross-encoder model to try, e.g. BAAI/bge-reranker-base")
    ap.add_argument("--candidates", type=int, help="how many fused hits the reranker re-scores")
    args = ap.parse_args()

    settings = load_settings()
    cfg = yaml.safe_load(settings.pipeline_file.read_text(encoding="utf-8"))["retrieval"]
    if args.rerank:
        cfg = {**cfg, "rerank_model": args.rerank}
    if args.candidates:
        cfg = {**cfg, "rerank_candidates": args.candidates}
    index = Index(settings.index_dir, settings.supersession_file, cfg, settings.as_of_date)
    scenarios = [json.loads(line) for line in args.eval.read_text(encoding="utf-8").splitlines() if line.strip()]
    queries = {}
    if args.answers.exists():
        for line in args.answers.read_text(encoding="utf-8").splitlines():
            a = json.loads(line)
            if a.get("debug"):
                queries[a["id"]] = a["debug"]["queries"]

    for k in args.top_k:
        per = recall(index, scenarios, queries, k)
        held = [v for s, v in per.items() if next(x for x in scenarios if x["id"] == s).get("held_out")]
        tune = [v for s, v in per.items() if not next(x for x in scenarios if x["id"] == s).get("held_out")]
        weak = {s: round(v, 2) for s, v in per.items() if v < 1}
        print(f"top_k={k} rerank={cfg.get('rerank_model')} candidates={cfg.get('rerank_candidates', 40)} recall tuning={statistics.fmean(tune):.3f} "
              f"held-out={statistics.fmean(held):.3f} below 1: {weak}")


if __name__ == "__main__":
    main()
