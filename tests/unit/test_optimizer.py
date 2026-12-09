from types import SimpleNamespace

import optimize.search as search_mod
from app.errors import TotalBudgetExceeded
from app.gateway.cost import CostMeter
from optimize.search import fallbacks, search, weakest_steps
from tests.conftest import make_model

STEPS = ["understand", "draft", "verify"]
SCENARIOS = [{"id": f"S{i}", "held_out": i > 8} for i in range(10)]


def planner_with(models):
    gw = SimpleNamespace(models={m.id: m for m in models}, meter=CostMeter(5.0))
    return SimpleNamespace(gateway=gw)


def fake_eval(quality_of, calls):
    async def evaluate(planner, scs, judge, overrides, concurrency):
        calls.append((dict(overrides), len(scs)))
        q = quality_of(overrides)
        price = {"cheap": 1, "mid": 2, "strong": 4}
        return {"quality": q, "accuracy": q, "hallucination_rate": 0.0, "retrieval_recall": 1.0, "errors": 0,
                "cost_per_answer_usd": sum(price[m] for m in overrides.values()) / 1000, "p50_ms": 1, "p95_ms": 2}
    return evaluate


MODELS = [make_model("strong", price=(4, 4)), make_model("cheap", price=(1, 1)), make_model("mid", price=(2, 2))]


async def test_upgrades_only_the_weak_step_and_stops_at_first_pass(monkeypatch, settings):
    calls = []
    monkeypatch.setattr(search_mod, "evaluate", fake_eval(lambda c: 0.9 if c["draft"] == "mid" else 0.5, calls))
    res = await search(planner_with(MODELS), SCENARIOS, STEPS, "strong", 0.8, log=lambda *_: None)
    assert res["passed"]
    assert {s: res["best"][s] for s in STEPS} == {"understand": "cheap", "draft": "mid", "verify": "cheap"}
    sample_runs = [n for _, n in calls if n == 6]
    assert len(sample_runs) == 2  # cheap/cheap/cheap screened, then draft upgraded and screened
    assert all(n in (6, 9) for _, n in calls)  # held-out scenarios are never used for the search
    assert res["fallbacks"]["draft"] == ["strong", "cheap"]


async def test_budget_exhaustion_returns_best_so_far(monkeypatch, settings):
    calls = []

    async def evaluate(planner, scs, judge, overrides, concurrency):
        if calls:
            raise TotalBudgetExceeded("Total budget would be exceeded")
        calls.append(1)
        return {"quality": 0.3, "accuracy": 0.3, "hallucination_rate": 0.0, "retrieval_recall": 1.0, "errors": 0,
                "cost_per_answer_usd": 0.001, "p50_ms": 1, "p95_ms": 2}

    monkeypatch.setattr(search_mod, "evaluate", evaluate)
    res = await search(planner_with(MODELS), SCENARIOS, STEPS, "strong", 0.8, log=lambda *_: None)
    assert not res["passed"] and "budget" in res["stopped"]
    assert res["best"]["quality"] == 0.3


def test_weakest_step_rules():
    base = {"hallucination_rate": 0.0, "retrieval_recall": 1.0}
    assert weakest_steps(base, STEPS)[0] == "draft"
    assert weakest_steps({**base, "hallucination_rate": 0.3}, STEPS)[0] == "verify"
    assert weakest_steps({**base, "retrieval_recall": 0.5}, STEPS)[0] == "understand"
    assert weakest_steps(base, STEPS + ["classify"])[-1] == "classify"  # new steps are still searched


def test_fallbacks_prefer_stronger_models():
    assert fallbacks("mid", ["cheap", "mid", "strong"]) == ["strong", "cheap"]


async def test_model_that_errors_is_skipped_for_that_step(monkeypatch, settings):
    calls = []

    async def evaluate(planner, scs, judge, overrides, concurrency):
        calls.append(dict(overrides))
        broken = overrides["draft"] == "mid"
        q = 0.9 if overrides["draft"] == "strong" else 0.4
        return {"quality": 0.0 if broken else q, "accuracy": q, "hallucination_rate": float("nan") if broken else 0.0,
                "retrieval_recall": 1.0, "errors": len(scs) if broken else 0,
                "cost_per_answer_usd": 0.001, "p50_ms": 1, "p95_ms": 2}

    monkeypatch.setattr(search_mod, "evaluate", evaluate)
    res = await search(planner_with(MODELS), SCENARIOS, STEPS, "strong", 0.8, log=lambda *_: None)
    assert res["passed"] and res["best"]["draft"] == "strong"
    assert [c["verify"] for c in calls[:3]] == ["cheap", "cheap", "cheap"]  # verify never blamed for the errors
