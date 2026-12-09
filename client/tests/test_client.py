import httpx
import pytest
import respx

from compliance_planner_client import (
    AsyncPlannerClient,
    BudgetExceededError,
    InvalidRequestError,
    PlannerClient,
    PlannerConnectionError,
    PlannerTimeoutError,
    RateLimitedError,
    ServerError,
)

URL = "http://planner.test"
OK = {
    "plan": [{"step": "Register the algo", "why": "Required by 05",
              "citations": [{"document": "05_x.pdf", "page": 7, "quote": "shall be registered"}]}],
    "not_allowed": [{"what": "Shared key", "alternative": "Unique key",
                     "citations": [{"document": "06_x.docx", "page": None, "quote": "unique"}]}],
    "open_questions": [{"question": "Crypto?", "why_unclear": "Not covered"}],
    "usage": {"cost_usd": 0.01, "input_tokens": 10, "output_tokens": 5, "latency_ms": 900,
              "models": [{"step": "draft", "model": "strong"}]},
}


def err(status, type_, msg="nope", **headers):
    return httpx.Response(status, json={"error": {"type": type_, "message": msg}}, headers=headers)


@pytest.fixture
def client():
    with PlannerClient(URL, backoff_s=0) as c:
        yield c


@respx.mock
def test_parses_typed_response(client):
    route = respx.post(f"{URL}/v1/plan").mock(return_value=httpx.Response(200, json=OK))
    r = client.plan("A broker wants to offer APIs", max_cost_usd=0.05)
    assert r.plan[0].citations[0].page == 7
    assert r.not_allowed[0].citations[0].page is None
    assert r.usage.models[0].model == "strong"
    assert route.calls[0].request.read() == b'{"scenario":"A broker wants to offer APIs","max_cost_usd":0.05}'


@pytest.mark.parametrize("status,type_,exc", [
    (402, "budget_exceeded", BudgetExceededError),
    (422, "invalid_request", InvalidRequestError),
    (500, "internal_error", ServerError),
])
@respx.mock
def test_non_retryable_errors_raise_at_once(client, status, type_, exc):
    route = respx.post(f"{URL}/v1/plan").mock(return_value=err(status, type_, "budget gone"))
    with pytest.raises(exc) as info:
        client.plan("A broker wants to offer APIs")
    assert route.call_count == 1
    assert info.value.status == status and info.value.type == type_


@respx.mock
def test_retries_rate_limit_then_succeeds(client):
    route = respx.post(f"{URL}/v1/plan").mock(
        side_effect=[err(429, "rate_limited", **{"retry-after": "0"}), err(503, "service_unavailable"),
                     httpx.Response(200, json=OK)])
    assert client.plan("A broker wants to offer APIs").plan
    assert route.call_count == 3


@respx.mock
def test_gives_up_after_max_retries(client):
    route = respx.post(f"{URL}/v1/plan").mock(return_value=err(504, "upstream_timeout"))
    with pytest.raises(PlannerTimeoutError):
        client.plan("A broker wants to offer APIs")
    assert route.call_count == 3


@respx.mock
def test_network_errors_are_typed(client):
    respx.post(f"{URL}/v1/plan").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(PlannerConnectionError):
        client.plan("A broker wants to offer APIs")


@respx.mock
def test_non_json_error_body_still_maps_by_status(client):
    respx.post(f"{URL}/v1/plan").mock(return_value=httpx.Response(429, text="<html>busy</html>"))
    with pytest.raises(RateLimitedError):
        PlannerClient(URL, max_retries=0).plan("A broker wants to offer APIs")


def test_rejects_bad_budget_before_sending():
    with pytest.raises(ValueError):
        PlannerClient(URL).plan("A broker wants to offer APIs", max_cost_usd=-1)


@respx.mock
async def test_async_client_retries_and_parses():
    respx.post(f"{URL}/v1/plan").mock(side_effect=[err(502, "upstream_error"), httpx.Response(200, json=OK)])
    async with AsyncPlannerClient(URL, backoff_s=0) as c:
        r = await c.plan("A broker wants to offer APIs")
    assert r.open_questions[0].question == "Crypto?"


@respx.mock
async def test_async_budget_error_not_retried():
    route = respx.post(f"{URL}/v1/plan").mock(return_value=err(402, "budget_exceeded"))
    async with AsyncPlannerClient(URL, backoff_s=0) as c:
        with pytest.raises(BudgetExceededError):
            await c.plan("A broker wants to offer APIs")
    assert route.call_count == 1
