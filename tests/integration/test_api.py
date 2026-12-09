import json

import httpx
import numpy as np
import pytest
import respx
from fastapi.testclient import TestClient

import app.api as api
from app.gateway.gateway import Gateway
from app.pipeline.orchestrator import Planner
from app.pipeline.retrieve import Index
from app.settings import load_settings

DOC_A = "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"
DOC_OLD = "10_NSE_2025-04-29_Trading-Software-Circular.pdf"
DOC_NEW = "11_NSE_2026-04-30_Trading-Software-Circular.pdf"
PAGES = [
    (DOC_A, 3, "Brokers shall not permit open APIs and allow access only through a unique vendor client "
               "specific API key and static IP whitelisted by the broker."),
    (DOC_A, 4, "Any algo provider shall require to be empaneled with Exchanges in a manner as stipulated."),
    (DOC_OLD, 9, "Old rule: algo orders with order type as Market Order are not permitted."),
    (DOC_NEW, 12, "Algo orders with order type as Market Order are not permitted."),
]


def fake_encode(texts):
    vecs = []
    for t in texts:
        v = np.zeros(64, dtype=np.float32)
        for w in t.lower().split():
            v[hash(w) % 64] += 1
        vecs.append(v / (np.linalg.norm(v) or 1))
    return np.array(vecs)


def fake_llm(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    system = body["messages"][0]["content"]
    if "search queries" in system:
        out = {"queries": ["shared API key", "empanelment algo provider"]}
    elif "compliance planning" in system:
        assert DOC_OLD not in body["messages"][1]["content"], "superseded document offered to the model"
        src = {line.split("]")[0][1:]: line for line in body["messages"][1]["content"].splitlines()
               if line.startswith("[S")}
        s_key = next(k for k, v in src.items() if "p" in v and DOC_A in v and "page 3" in v)
        s_emp = next(k for k, v in src.items() if DOC_A in v and "page 4" in v)
        out = {
            "plan": [
                {"step": "Get empanelled with the exchange", "why": "01 requires it",
                 "citations": [{"source": s_emp, "quote": "algo provider shall require to be empaneled with Exchanges"}]},
                {"step": "Invented step", "why": "made up",
                 "citations": [{"source": s_emp, "quote": "brokers must pay a fee of ten crore rupees every month"}]},
            ],
            "not_allowed": [{"what": "One shared API key", "alternative": "Unique key per client",
                             "citations": [{"source": s_key, "quote": "allow access only through a unique vendor "
                                                                      "client specific API key"}]}],
            "open_questions": [{"question": "Does it cover crypto?", "why_unclear": "Not covered"}],
        }
    else:
        n = body["messages"][1]["content"].count("Item ")
        out = {"results": [{"id": i, "supported": True, "reason": "ok"} for i in range(1, n + 1)]}
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out)}}],
                                     "usage": {"prompt_tokens": 1000, "completion_tokens": 200}})


@pytest.fixture
def client(tmp_path, monkeypatch):
    idx = tmp_path / "index"
    idx.mkdir()
    chunks = [{"chunk_id": f"{d[:2]}#p{p}#0", "document": d, "page": p, "clause": None, "text": t,
               "extraction": "text"} for d, p, t in PAGES]
    (idx / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks))
    (idx / "pages.jsonl").write_text("\n".join(json.dumps({"document": d, "page": p, "text": t}) for d, p, t in PAGES))
    np.save(idx / "embeddings.npy", fake_encode([c["text"] for c in chunks]))
    sup = tmp_path / "supersession.yaml"
    sup.write_text(f"documents:\n  {DOC_A}: {{type: sebi_circular, date: 2025-02-04, status: current}}\n"
                   f"  {DOC_OLD}: {{type: nse_circular, date: 2025-04-29, status: current, replaced_by: {DOC_NEW}}}\n"
                   f"  {DOC_NEW}: {{type: nse_circular, date: 2026-04-30, status: current}}\n")
    models = tmp_path / "models.yaml"
    models.write_text("models:\n  - id: fake\n    api: openai\n    base_url: https://fake.test/v1\n"
                      "    api_key_env: FAKE_KEY\n    model: fake-1\n"
                      "    price_per_million_tokens: {input: 1.0, output: 2.0}\n"
                      "    limits: {requests_per_minute: 1000, tokens_per_minute: 10000000}\n")
    for k, v in {"FAKE_KEY": "x", "INDEX_DIR": str(idx), "SUPERSESSION_FILE": str(sup), "MODELS_FILE": str(models),
                 "SELECTED_FILE": str(tmp_path / "none.yaml"), "AS_OF_DATE": "2026-12-08",
                 "PER_REQUEST_CAP_USD": "0.05", "TOTAL_BUDGET_USD": "1"}.items():
        monkeypatch.setenv(k, v)

    def build(settings):
        cfg = {"per_query": 10, "top_k": 4, "rrf_k": 60}
        index = Index(settings.index_dir, settings.supersession_file, cfg, settings.as_of_date, encoder=fake_encode)
        return Planner(settings, Gateway.from_settings(settings), index)

    monkeypatch.setattr(api.Planner, "from_settings", staticmethod(build))
    monkeypatch.setattr(api, "load_dotenv", lambda: None)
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
    assert data["usage"]["input_tokens"] == 3000 and data["usage"]["cost_usd"] == pytest.approx(3 * 0.0014)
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
    from app.pipeline.retrieve import document_status
    import datetime as dt
    meta = {DOC_OLD: {"date": "2025-04-29", "replaced_by": DOC_NEW}, DOC_NEW: {"date": "2026-04-30"}}
    assert document_status(meta, dt.date(2026, 12, 1))[DOC_OLD]["status"] == "superseded"
    assert document_status(meta, dt.date(2026, 1, 1))[DOC_OLD]["status"] == "current"
    assert document_status(meta, dt.date(2026, 1, 1))[DOC_NEW]["status"] == "not_in_force"
