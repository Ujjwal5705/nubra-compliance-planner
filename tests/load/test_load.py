"""30 parallel /v1/plan requests against fake providers.

The limiter window is shrunk from 60 s to 1 s so the test runs in seconds. The code path is the
same: if no 1-second window ever holds more than RPM calls, a 60-second one would not either.
"""

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app import api
from app.gateway.rate_limiter import ModelLimiter
from tests.fakes import fake_llm, setup_env

RPM = 10
PARALLEL = 30
SCENARIO = {"scenario": "A fintech wants to use one shared API key for all of its users."}


def two_models(rpm=RPM):
    entry = ("  - id: {id}\n    api: openai\n    base_url: https://{id}.test/v1\n    api_key_env: FAKE_KEY\n"
             "    model: {id}-1\n    price_per_million_tokens: {{input: 1.0, output: 2.0}}\n"
             f"    limits: {{{{requests_per_minute: {rpm}, tokens_per_minute: 10000000}}}}\n")
    return "models:\n" + entry.format(id="a") + entry.format(id="b")


def run_parallel(client, n=PARALLEL):
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(lambda _: client.post("/v1/plan", json=SCENARIO), range(n)))


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    def make(provider_a=fake_llm, provider_b=fake_llm, window_s=1.0, **env):
        setup_env(tmp_path, monkeypatch, two_models(), RATE_LIMIT_WAIT_S=60, MAX_RETRIES=1, **env)
        calls = defaultdict(list)

        def record(name, fn):
            def handler(request):
                calls[name].append(time.monotonic())
                return fn(request)
            return handler

        mock = respx.mock(assert_all_called=False)
        mock.start()
        mock.post("https://a.test/v1/chat/completions").mock(side_effect=record("a", provider_a))
        mock.post("https://b.test/v1/chat/completions").mock(side_effect=record("b", provider_b))
        mock.route(host="testserver").pass_through()
        client = TestClient(api.app)
        client.__enter__()
        gw = api.app.state.planner.gateway
        gw.limiters = {m.id: ModelLimiter(m.limits.requests_per_minute, m.limits.tokens_per_minute, window_s=window_s)
                       for m in gw.models.values()}
        stack.append((client, mock))
        return client, calls, gw

    stack = []
    yield make
    for client, mock in stack:
        client.__exit__(None, None, None)
        mock.stop()


def max_in_window(stamps, window):
    stamps = sorted(stamps)
    return max((sum(1 for s in stamps[i:] if s < t + window) for i, t in enumerate(stamps)), default=0)


def test_30_parallel_requests_respect_rpm_and_totals_are_exact(make_client):
    client, calls, gw = make_client()
    responses = run_parallel(client)
    assert [r.status_code for r in responses] == [200] * PARALLEL
    for name, stamps in calls.items():
        assert max_in_window(stamps, 1.0) <= RPM, f"model {name} broke its rate limit"
    usages = [r.json()["usage"] for r in responses]
    assert gw.meter.spent == pytest.approx(sum(u["cost_usd"] for u in usages), abs=1e-9)
    assert gw.meter.input_tokens == sum(u["input_tokens"] for u in usages)
    assert gw.meter.output_tokens == sum(u["output_tokens"] for u in usages)
    assert gw.meter.reserved == pytest.approx(0, abs=1e-12)


def test_total_budget_never_crossed_under_parallel_load(make_client):
    client, _, gw = make_client(TOTAL_BUDGET_USD=0.03)
    responses = run_parallel(client)
    codes = {r.status_code for r in responses}
    assert codes <= {200, 402} and 402 in codes and 200 in codes
    assert all(r.json()["error"]["type"] == "budget_exceeded" for r in responses if r.status_code == 402)
    assert gw.meter.spent <= 0.03
    assert gw.meter.reserved == pytest.approx(0, abs=1e-12)


def test_provider_down_falls_back_to_second_model(make_client):
    client, calls, _ = make_client(provider_a=lambda req: httpx.Response(503))
    responses = run_parallel(client, 25)
    assert all(r.status_code == 200 for r in responses)
    assert all({m["model"] for m in r.json()["usage"]["models"]} == {"b"} for r in responses)
    # Without the circuit breaker every call tried a twice (150 calls). Once a fails its retries,
    # its circuit opens and later calls go straight to b.
    assert 0 < len(calls["a"]) < 25 * 3 * 2 / 2


def test_provider_timeout_falls_back_and_is_charged_worst_case(make_client):
    def hang(request):
        raise httpx.ReadTimeout("provider too slow")

    client, _, gw = make_client(provider_a=hang)
    responses = run_parallel(client, 25)
    assert all(r.status_code == 200 for r in responses)
    # timed-out attempts are booked at their reserved worst case, so spend > what b alone cost
    assert gw.meter.spent > sum(r.json()["usage"]["cost_usd"] for r in responses) - 1e-9


def test_all_providers_down_gives_clean_502(make_client):
    client, _, _ = make_client(provider_a=lambda r: httpx.Response(500), provider_b=lambda r: httpx.Response(500))
    r = client.post("/v1/plan", json=SCENARIO)
    assert r.status_code == 502 and r.json()["error"]["type"] == "upstream_error"


def test_slow_search_work_does_not_block_other_requests(tmp_path, monkeypatch):
    """A CPU-heavy reranker once ran inside the event loop and queued every request behind it."""
    def slow_reranker(query, texts):
        time.sleep(0.5)  # stands in for a cross-encoder on CPU
        return [0.5] * len(texts)

    setup_env(tmp_path, monkeypatch, reranker=slow_reranker)
    with respx.mock(assert_all_called=False) as mock:
        mock.post("https://fake.test/v1/chat/completions").mock(side_effect=fake_llm)
        mock.route(host="testserver").pass_through()
        with TestClient(api.app) as client:
            t0 = time.monotonic()
            responses = run_parallel(client, 6)
            wall = time.monotonic() - t0
    assert all(r.status_code == 200 for r in responses)
    assert wall < 6 * 0.5 * 0.7  # in sequence it would take at least 3 s
