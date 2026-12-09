import asyncio

import httpx
import pytest
import respx

from app.errors import BudgetExceeded, ConfigError, RateLimited, UpstreamError, UpstreamTimeout
from app.gateway.cost import CostMeter, RequestBudget
from app.gateway.gateway import Gateway
from app.gateway.rate_limiter import SlidingWindow
from app.gateway.registry import load_models
from tests.conftest import make_model, no_sleep

MSG = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}]


def ok(text="hi", pin=100, pout=20):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}],
                                     "usage": {"prompt_tokens": pin, "completion_tokens": pout}})


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    async def sleep(self, s):
        self.t += s
        await asyncio.sleep(0)


async def test_sliding_window_never_exceeds_limit_in_any_minute():
    clock = FakeClock()
    w = SlidingWindow(60, clock=clock, sleep=clock.sleep)
    stamps = []

    async def call():
        await w.acquire(1)
        stamps.append(clock.t)

    await asyncio.gather(*(call() for _ in range(200)))
    stamps.sort()
    assert len(stamps) == 200
    for i, t in enumerate(stamps):  # count calls in [t, t+60)
        assert sum(1 for s in stamps[i:] if s < t + 60) <= 60


async def test_token_window_blocks_until_old_usage_expires():
    clock = FakeClock()
    w = SlidingWindow(1000, clock=clock, sleep=clock.sleep)
    await w.acquire(800)
    clock.t = 10
    await w.acquire(500)  # must wait for the 800 to leave the window at t=60
    assert clock.t >= 60


async def test_budget_never_crossed_and_totals_exact_under_parallel_load():
    meter = CostMeter(total_budget=0.30)

    async def one_request():
        req = RequestBudget(cap=0.05)
        try:
            r = meter.reserve(req, 0.04)
            await asyncio.sleep(0.001)
            meter.settle(req, r, 0.01, 10, 5)
            return req
        except BudgetExceeded:
            return None

    results = await asyncio.gather(*(one_request() for _ in range(50)))
    done = [r for r in results if r]
    assert meter.spent <= meter.total_budget
    assert meter.reserved == pytest.approx(0)
    assert meter.spent == pytest.approx(sum(r.spent for r in done))
    assert meter.input_tokens == 10 * len(done)
    assert 7 <= len(done) <= 30  # some refused while others held reservations, none overspent


def test_per_request_cap_refuses_before_spending():
    meter = CostMeter(5.0)
    req = RequestBudget(cap=0.001)
    with pytest.raises(BudgetExceeded, match="Per-request cap"):
        meter.reserve(req, 0.01)
    assert meter.spent == 0 and meter.reserved == 0


@respx.mock
async def test_retries_then_succeeds(settings):
    route = respx.post("https://m1.test/v1/chat/completions").mock(
        side_effect=[httpx.Response(500), httpx.Response(429, headers={"retry-after": "1"}), ok("done")]
    )
    gw = Gateway({"m1": make_model()}, settings, sleep=no_sleep)
    req = RequestBudget(cap=1.0)
    assert await gw.complete(req, "draft", MSG, 100) == "done"
    assert route.call_count == 3
    assert req.input_tokens == 100 and req.output_tokens == 20
    assert [c["ok"] for c in req.calls] == [False, False, True]
    assert req.spent == pytest.approx((100 * 1 + 20 * 2) / 1e6)


@respx.mock
async def test_falls_back_when_first_provider_is_down(settings):
    respx.post("https://a.test/v1/chat/completions").mock(return_value=httpx.Response(503))
    respx.post("https://b.test/v1/chat/completions").mock(return_value=ok("from b"))
    gw = Gateway({"a": make_model("a"), "b": make_model("b")}, settings, sleep=no_sleep)
    req = RequestBudget(cap=1.0)
    assert await gw.complete(req, "draft", MSG, 100) == "from b"
    assert [c["model"] for c in req.calls if c["ok"]] == ["b"]


@respx.mock
async def test_timeout_on_all_models_gives_upstream_timeout_and_books_worst_case(settings):
    respx.post("https://a.test/v1/chat/completions").mock(side_effect=httpx.ReadTimeout("slow"))
    gw = Gateway({"a": make_model("a")}, settings, sleep=no_sleep)
    req = RequestBudget(cap=1.0)
    with pytest.raises(UpstreamTimeout):
        await gw.complete(req, "draft", MSG, 100)
    assert req.spent > 0 and gw.meter.reserved == pytest.approx(0)


@respx.mock
async def test_all_rate_limited_gives_rate_limited(settings):
    respx.post("https://a.test/v1/chat/completions").mock(return_value=httpx.Response(429))
    gw = Gateway({"a": make_model("a")}, settings, sleep=no_sleep)
    with pytest.raises(RateLimited):
        await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 100)


@respx.mock
async def test_bad_request_is_not_retried(settings):
    route = respx.post("https://a.test/v1/chat/completions").mock(return_value=httpx.Response(400))
    gw = Gateway({"a": make_model("a")}, settings, sleep=no_sleep)
    with pytest.raises(UpstreamError):
        await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 100)
    assert route.call_count == 1


@respx.mock
async def test_budget_error_makes_no_call(settings):
    route = respx.post("https://a.test/v1/chat/completions").mock(return_value=ok())
    gw = Gateway({"a": make_model("a", price=(1000, 1000))}, settings, sleep=no_sleep)
    with pytest.raises(BudgetExceeded):
        await gw.complete(RequestBudget(cap=0.01), "draft", MSG, 1000)
    assert route.call_count == 0


@respx.mock
async def test_anthropic_adapter_sends_system_separately(settings):
    route = respx.post("https://c.test/v1/messages").mock(return_value=httpx.Response(200, json={
        "content": [{"type": "text", "text": "claude says"}], "usage": {"input_tokens": 7, "output_tokens": 3}}))
    gw = Gateway({"c": make_model("c", api="anthropic")}, settings, sleep=no_sleep)
    req = RequestBudget(cap=1.0)
    assert await gw.complete(req, "draft", MSG, 50) == "claude says"
    body = route.calls[0].request
    sent = httpx.Response(200, content=body.content).json()
    assert sent["system"] == "be brief" and all(m["role"] != "system" for m in sent["messages"])
    assert body.headers["x-api-key"] == "sk-test"
    assert req.input_tokens == 7


@respx.mock
async def test_bedrock_converse_adapter(settings):
    model = make_model("br", api="bedrock").model_copy(update={"model": "global.anthropic.claude-x-v1:0",
                                                               "extra_body": {"additionalModelRequestFields": {}}})
    route = respx.post("https://br.test/v1/model/global.anthropic.claude-x-v1%3A0/converse").mock(
        return_value=httpx.Response(200, json={"output": {"message": {"content": [{"text": "from bedrock"}]}},
                                               "usage": {"inputTokens": 11, "outputTokens": 4}}))
    gw = Gateway({"br": model}, settings, sleep=no_sleep)
    req = RequestBudget(cap=1.0)
    assert await gw.complete(req, "draft", MSG, 50) == "from bedrock"
    sent = httpx.Response(200, content=route.calls[0].request.content).json()
    assert sent["system"] == [{"text": "be brief"}]
    assert sent["messages"] == [{"role": "user", "content": [{"text": "hello"}]}]
    assert sent["inferenceConfig"]["maxTokens"] == 50 and "additionalModelRequestFields" in sent
    assert route.calls[0].request.headers["authorization"] == "Bearer sk-test"
    assert (req.input_tokens, req.output_tokens) == (11, 4)


def test_selection_order_skips_unknown_and_keyless_models(settings, monkeypatch):
    monkeypatch.delenv("OTHER_KEY", raising=False)
    models = {"a": make_model("a"), "b": make_model("b"), "c": make_model("c", key_env="OTHER_KEY")}
    gw = Gateway(models, settings, {"steps": {"draft": "b"}, "fallbacks": {"draft": ["gone", "c", "a"]}})
    assert [m.id for m in gw.chain("draft")] == ["b", "a"]
    assert [m.id for m in gw.chain("verify")] == ["a", "b"]  # no selection: config order
    assert [m.id for m in gw.chain("draft", override="a")] == ["a"]
    with pytest.raises(ConfigError, match="OTHER_KEY"):
        gw.chain("draft", override="c")


def test_bad_model_config_names_the_entry(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text("models:\n  - id: cheap\n    api: gemini\n    base_url: x\n    api_key_env: K\n    model: m\n"
                 "    price_per_million_tokens: {input: 1, output: 1}\n"
                 "    limits: {requests_per_minute: 1, tokens_per_minute: 1}\n")
    with pytest.raises(ConfigError, match="cheap"):
        load_models(p)


@respx.mock
async def test_temperature_null_is_not_sent_and_provider_message_is_kept(settings):
    model = make_model("k").model_copy(update={"temperature": None})
    route = respx.post("https://k.test/v1/chat/completions").mock(side_effect=[
        httpx.Response(400, json={"message": "This model doesn't support the temperature field."}), ok("fine")])
    gw = Gateway({"k": model}, settings, sleep=no_sleep)
    with pytest.raises(UpstreamError, match="temperature field"):
        await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 50)
    assert await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 50) == "fine"
    sent = httpx.Response(200, content=route.calls[1].request.content).json()
    assert "temperature" not in sent


@respx.mock
async def test_circuit_breaker_makes_later_requests_skip_a_failing_model(settings):
    a = respx.post("https://a.test/v1/chat/completions").mock(return_value=httpx.Response(429))
    respx.post("https://b.test/v1/chat/completions").mock(return_value=ok("from b"))
    gw = Gateway({"a": make_model("a"), "b": make_model("b")}, settings, sleep=no_sleep)
    assert await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 50) == "from b"
    first = a.call_count
    assert first == settings.max_retries + 1
    for _ in range(5):  # circuit open: a is not tried again, b answers at once
        assert await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 50) == "from b"
    assert a.call_count == first
    gw.clock = lambda: 10**9  # cooldown over: a goes back to the front
    assert [m.id for m in gw.chain("draft")] == ["a", "b"]


async def test_budget_holds_even_when_provider_bills_the_maximum_possible_tokens(settings):
    """The reservation is a hard bound, so the worst billing a provider could send still fits."""
    from app.gateway.adapters import max_input_tokens

    def worst(request):
        body = httpx.Response(200, content=request.content).json()
        return ok("x", pin=max_input_tokens(body["messages"]), pout=body["max_tokens"])

    meter = CostMeter(total_budget=0.01)
    gw = Gateway({"a": make_model("a", price=(5, 25))}, settings, meter=meter, sleep=no_sleep)
    with respx.mock:
        respx.post("https://a.test/v1/chat/completions").mock(side_effect=worst)

        async def one():
            try:
                await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 100)
            except BudgetExceeded:
                pass

        await asyncio.gather(*(one() for _ in range(50)))
    assert 0 < meter.spent <= 0.01 and meter.reserved == pytest.approx(0, abs=1e-12)


@respx.mock
async def test_rejected_calls_free_their_token_reservation(settings):
    respx.post("https://a.test/v1/chat/completions").mock(return_value=httpx.Response(429))
    respx.post("https://b.test/v1/chat/completions").mock(return_value=ok())
    gw = Gateway({"a": make_model("a"), "b": make_model("b")}, settings, sleep=no_sleep)
    await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 500)
    tokens = gw.limiters["a"].tokens
    assert tokens._used(tokens.clock()) == 0  # four rejected calls, no tokens held
    assert gw.limiters["a"].requests._used(tokens.clock()) == settings.max_retries + 1  # but the requests count


@respx.mock
async def test_gpt5_style_config_sends_max_completion_tokens_and_no_temperature(settings):
    model = make_model("o").model_copy(update={"max_tokens_field": "max_completion_tokens", "temperature": None})
    route = respx.post("https://o.test/v1/chat/completions").mock(return_value=ok())
    gw = Gateway({"o": model}, settings, sleep=no_sleep)
    await gw.complete(RequestBudget(cap=1.0), "draft", MSG, 321)
    sent = httpx.Response(200, content=route.calls[0].request.content).json()
    assert sent["max_completion_tokens"] == 321 and "max_tokens" not in sent and "temperature" not in sent
