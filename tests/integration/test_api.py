import pytest
import respx
from fastapi.testclient import TestClient

from app import api
from tests.fakes import DOC_A, DOC_NEW, DOC_OLD, fake_llm, setup_env


@pytest.fixture
def client(tmp_path, monkeypatch):
    setup_env(tmp_path, monkeypatch)
    with respx.mock(assert_all_called=False) as mock:
        mock.post("https://fake.test/v1/chat/completions").mock(side_effect=fake_llm)
        mock.route(host="testserver").pass_through()
        with TestClient(api.app) as c:
            yield c


def test_plan_has_exact_shape_and_verified_citations(client):
    r = client.post("/v1/plan", json={"scenario": "A fintech wants to use one shared API key for all users."})
    assert r.status_code == 200, r.text
    data = r.json()
    assert set(data) == {"plan", "not_allowed", "open_questions", "usage"}
    assert set(data["usage"]) == {"cost_usd", "input_tokens", "output_tokens", "latency_ms", "models"}
    assert [p["step"] for p in data["plan"]] == ["Get empanelled with the exchange"]
    assert data["plan"][0]["citations"][0] == {"document": DOC_A, "page": 4,
                                               "quote": "algo provider shall require to be empaneled with Exchanges"}
    assert data["not_allowed"][0]["citations"][0]["page"] == 3
    # the invented quote was caught and moved, not silently kept
    assert any("Invented step" in q["question"] for q in data["open_questions"])
    u = data["usage"]
    assert u["output_tokens"] == 600  # three calls, 200 each
    assert u["cost_usd"] == pytest.approx((u["input_tokens"] * 1.0 + u["output_tokens"] * 2.0) / 1e6, abs=1e-6)
    assert {m["step"] for m in data["usage"]["models"]} == {"understand", "draft", "verify"}


def test_validation_error_format(client):
    r = client.post("/v1/plan", json={"scenario": "short", "max_cost_usd": -1})
    assert r.status_code == 422
    assert r.json()["error"]["type"] == "invalid_request"
    assert "scenario" in r.json()["error"]["message"]


def test_tiny_budget_is_refused_cleanly(client):
    r = client.post("/v1/plan", json={"scenario": "A fintech wants to use one shared API key.", "max_cost_usd": 1e-7})
    assert r.status_code == 402
    assert r.json()["error"]["type"] == "budget_exceeded"


def test_unknown_route_uses_error_format(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.json()["error"]["type"] == "invalid_request"


def test_missing_key_names_the_variable(client, monkeypatch):
    monkeypatch.delenv("FAKE_KEY")
    r = client.post("/v1/plan", json={"scenario": "A fintech wants to use one shared API key."})
    assert r.status_code == 503 and "FAKE_KEY" in r.json()["error"]["message"]


def test_superseded_document_status():
    import datetime as dt

    from app.pipeline.retrieve import document_status
    meta = {DOC_OLD: {"date": "2025-04-29", "replaced_by": DOC_NEW}, DOC_NEW: {"date": "2026-04-30"}}
    assert document_status(meta, dt.date(2026, 12, 1))[DOC_OLD]["status"] == "superseded"
    assert document_status(meta, dt.date(2026, 1, 1))[DOC_OLD]["status"] == "current"
    assert document_status(meta, dt.date(2026, 1, 1))[DOC_NEW]["status"] == "not_in_force"


def test_reranker_reorders_candidates(tmp_path, monkeypatch):
    import datetime as dt

    from app.pipeline.retrieve import Index
    from tests.fakes import fake_encode
    setup_env(tmp_path, monkeypatch)
    cfg = {"per_query": 10, "top_k": 1, "rrf_k": 60, "rerank_candidates": 10}
    favour_empanel = lambda q, texts: [1.0 if "empaneled" in t else 0.1 for t in texts]
    idx = Index(tmp_path / "index", tmp_path / "supersession.yaml", cfg, dt.date(2026, 12, 8),
                encoder=fake_encode, reranker=favour_empanel)
    top = idx.search(["shared API key"])
    assert "empaneled" in top[0]["text"]
    assert all(c["document"] != DOC_OLD for c in idx.search(["market order"], top_k=10))  # superseded stays out
