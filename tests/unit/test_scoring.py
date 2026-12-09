from eval.run import percentile
from eval.scoring import accuracy, citation_hit

SC = {
    "must_include": [
        {"point": "A", "section": "plan", "citations": [{"document": "01.pdf", "page": 3}]},
        {"point": "B", "section": "not_allowed", "citations": [{"document": "12.pdf", "page": 2}]},
        {"point": "C", "section": "open_questions"},
    ],
    "must_not_include": ["X"],
    "must_not_cite": ["10.pdf"],
}


def answer(*cites):
    return {"plan": [{"step": "s", "why": "w", "citations": [{"document": d, "page": p, "quote": "q"} for d, p in cites]}],
            "not_allowed": [], "open_questions": []}


def test_citation_hit_allows_one_page_off_and_word_files():
    assert citation_hit([{"document": "01.pdf", "page": 3}], [("01.pdf", 4)])
    assert not citation_hit([{"document": "01.pdf", "page": 3}], [("01.pdf", 5)])
    assert citation_hit([{"document": "06.docx", "page": None}], [("06.docx", None)])
    assert citation_hit([], [])


def test_accuracy_full_half_and_wrong_section():
    verdict = {"points": [{"id": 1, "covered": True, "section": "plan"},          # right doc cited -> 1
                          {"id": 2, "covered": True, "section": "not_allowed"},   # 12.pdf not cited -> 0.5
                          {"id": 3, "covered": True, "section": "plan"}],         # wrong section -> 0
               "forbidden": [{"id": 1, "asserted": False}]}
    acc, detail = accuracy(SC, answer(("01.pdf", 3)), verdict)
    assert [d["score"] for d in detail] == [1.0, 0.5, 0.0]
    assert acc == 1.5 / 3


def test_forbidden_statement_and_superseded_citation_are_penalised():
    verdict = {"points": [{"id": 1, "covered": True, "section": "plan"}], "forbidden": [{"id": 1, "asserted": True}]}
    acc, _ = accuracy(SC, answer(("01.pdf", 3), ("10.pdf", 33)), verdict)
    assert acc == 0.0  # 1 point earned, minus 1 forbidden, minus 1 superseded citation, floored at 0


def test_broken_judge_output_scores_zero_not_full():
    acc, _ = accuracy(SC, answer(("01.pdf", 3)), {})
    assert acc == 0.0


def test_percentile():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95
    assert percentile([], 50) == 0.0


async def test_request_cap_refusal_is_a_failed_row_but_total_budget_stops_the_run():
    from types import SimpleNamespace

    import pytest

    from app.errors import BudgetExceeded, TotalBudgetExceeded
    from eval.run import run_one

    async def capped(*a, **k):
        raise BudgetExceeded("Per-request cap $0.05 would be exceeded")

    row = await run_one(SimpleNamespace(run=capped), "judge", {"id": "S1", "scenario": "x"}, None)
    assert row["quality"] == 0.0 and "budget_exceeded" in row["error"]

    async def spent(*a, **k):
        raise TotalBudgetExceeded("Total budget would be exceeded")

    with pytest.raises(TotalBudgetExceeded):
        await run_one(SimpleNamespace(run=spent), "judge", {"id": "S1", "scenario": "x"}, None)


def test_factual_point_may_sit_in_either_listed_section():
    sc = {"must_include": [{"point": "No, not required", "section": ["plan", "not_allowed"]}],
          "must_not_include": [], "must_not_cite": []}
    acc, _ = accuracy(sc, answer(), {"points": [{"id": 1, "covered": True, "section": "not_allowed"}]})
    assert acc == 1.0
    acc, _ = accuracy(sc, answer(), {"points": [{"id": 1, "covered": True, "section": "open_questions"}]})
    assert acc == 0.0


async def test_total_budget_stop_cancels_the_other_scenarios():
    import asyncio
    from types import SimpleNamespace

    import pytest

    from app.errors import TotalBudgetExceeded
    from eval.run import evaluate

    finished = []

    async def run(scenario, overrides=None):
        if scenario == "boom":
            raise TotalBudgetExceeded("Total budget would be exceeded")
        await asyncio.sleep(0.2)
        finished.append(scenario)

    with pytest.raises(TotalBudgetExceeded):
        await evaluate(SimpleNamespace(run=run), [{"id": "a", "scenario": "boom"}, {"id": "b", "scenario": "slow"}],
                       "judge", concurrency=2)
    await asyncio.sleep(0.3)
    assert finished == []  # the slow scenario was cancelled, not left running
