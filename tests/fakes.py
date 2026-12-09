import json

import httpx
import numpy as np

from app import api
from app.gateway.gateway import Gateway
from app.pipeline.orchestrator import Planner
from app.pipeline.retrieve import Index

DOC_A = "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"
DOC_OLD = "10_NSE_2025-04-29_Trading-Software-Circular.pdf"
DOC_NEW = "11_NSE_2026-04-30_Trading-Software-Circular.pdf"
PAGES = [
    (DOC_A, 3, ("Brokers shall not permit open APIs and allow access only through a unique vendor client "
                "specific API key and static IP whitelisted by the broker.")),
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
    prompt = sum(len(m["content"]) for m in body["messages"]) // 4  # about 4 characters per token
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out)}}],
                                     "usage": {"prompt_tokens": prompt, "completion_tokens": 200}})



ONE_MODEL = ("models:\n  - id: fake\n    api: openai\n    base_url: https://fake.test/v1\n"
             "    api_key_env: FAKE_KEY\n    model: fake-1\n"
             "    price_per_million_tokens: {input: 1.0, output: 2.0}\n"
             "    limits: {requests_per_minute: 1000, tokens_per_minute: 10000000}\n")


def setup_env(tmp_path, monkeypatch, models_yaml: str = ONE_MODEL, reranker=None, **env):
    """Tiny index + config on disk, env pointing at it, and the API building a Planner with a fake encoder."""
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
    models.write_text(models_yaml)
    base = {"FAKE_KEY": "x", "INDEX_DIR": str(idx), "SUPERSESSION_FILE": str(sup), "MODELS_FILE": str(models),
            "SELECTED_FILE": str(tmp_path / "none.yaml"), "AS_OF_DATE": "2026-12-08",
            "PER_REQUEST_CAP_USD": "0.05", "TOTAL_BUDGET_USD": "1"}
    for k, v in {**base, **env}.items():
        monkeypatch.setenv(k, str(v))

    def build(settings):
        cfg = {"per_query": 10, "top_k": 4, "rrf_k": 60}
        index = Index(settings.index_dir, settings.supersession_file, cfg, settings.as_of_date, encoder=fake_encode,
                      reranker=reranker)
        return Planner(settings, Gateway.from_settings(settings), index)

    monkeypatch.setattr(api.Planner, "from_settings", staticmethod(build))
    monkeypatch.setattr(api, "load_dotenv", lambda: None)
