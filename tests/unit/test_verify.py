from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.pipeline.verify import find_quote, verify

DOCUMENT = "rule.pdf"
PAGE = "The broker may maintain a record of all orders."


def fixture_data(quote, step):
    draft = {"plan": [{"step": step, "why": "", "citations": [{"source": "S1", "quote": quote}]}]}
    chunks = [{"document": DOCUMENT, "page": 1}]
    index = SimpleNamespace(pages={(DOCUMENT, 1): PAGE}, status=lambda _: "current")
    return draft, chunks, index


def context(verdict):
    return SimpleNamespace(
        gateway=SimpleNamespace(complete=AsyncMock(return_value=verdict)),
        budget=None,
        prompts_dir=Path("app/pipeline/prompts"),
        verify_threshold=90,
        max_tokens={"verify": 2000},
        overrides={},
    )


async def test_fuzzy_match_uses_source_wording_for_judge_and_response():
    draft, chunks, index = fixture_data("the broker must maintain a record of all orders", "Keep an order log")
    ctx = context('{"results": [{"id": 1, "supported": true}]}')

    answer, report = await verify(ctx, draft, chunks, index)

    assert report["not_found"] == 0
    prompt = ctx.gateway.complete.await_args.args[2][1]["content"]
    assert 'Quote: "The broker may maintain a record of all orders"' in prompt
    assert answer["plan"][0]["citations"] == [
        {"document": DOCUMENT, "page": 1, "quote": "The broker may maintain a record of all orders"}
    ]
    assert find_quote("the broker must maintain a record of all orders", PAGE) is None


@pytest.mark.parametrize("verdict", [
    '{"results": []}',
    '{"results": [{"id": 1, "supported": "false"}]}',
    "unparseable response",
])
async def test_unconfirmed_citation_becomes_open_question(verdict):
    draft, chunks, index = fixture_data(PAGE, "Keep an order log")

    answer, report = await verify(context(verdict), draft, chunks, index)

    assert answer["plan"] == []
    assert "Keep an order log" in answer["open_questions"][0]["question"]
    assert report["unsupported"] == 1
