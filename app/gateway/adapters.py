"""One call shape for both APIs: messages in, (text, input_tokens, output_tokens) out."""

from dataclasses import dataclass
from urllib.parse import quote

import httpx

from app.errors import ProviderError, ProviderRateLimited, ProviderTimeout
from app.gateway.registry import ModelConfig


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


def estimate_tokens(text: str) -> int:
    """Typical token count (about 3 to 4 characters per token). Used for rate limits, where a
    wrong guess only costs speed."""
    return len(text) // 3 + 1


def max_input_tokens(messages: list[dict]) -> int:
    """A hard upper bound, used for budgets. A byte-level tokenizer cannot produce more tokens
    than the text has UTF-8 bytes, plus a few template tokens per message."""
    return sum(len(m["content"].encode("utf-8")) + 16 for m in messages)


def _temp(model: ModelConfig, key: str) -> dict:
    return {} if model.temperature is None else {key: model.temperature}


def _raise_for_status(r: httpx.Response, model: ModelConfig) -> None:
    if r.status_code < 400:
        return
    # Status, model id and the provider's own short message field. Never the whole body.
    msg = f"{model.id}: provider returned HTTP {r.status_code}"
    try:
        body = r.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        err = body.get("error")
        detail = err.get("message") if isinstance(err, dict) else body.get("message")
        if isinstance(detail, str) and detail:
            msg += f" ({detail[:200]})"
    if r.status_code == 429:
        ra = r.headers.get("retry-after")
        raise ProviderRateLimited(msg, float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
    raise ProviderError(msg, retryable=r.status_code >= 500 or r.status_code == 408)


async def _openai(http, model, messages, max_tokens, timeout) -> Completion:
    r = await http.post(
        model.base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {model.api_key()}"},
        json={"model": model.model, "messages": messages, model.max_tokens_field: max_tokens, **_temp(model, "temperature"),
              **model.extra_body},
        timeout=timeout,
    )
    _raise_for_status(r, model)
    data = r.json()
    text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    usage = data.get("usage") or {}
    return Completion(
        text,
        usage.get("prompt_tokens") or estimate_tokens(" ".join(m["content"] for m in messages)),
        usage.get("completion_tokens") or estimate_tokens(text),
    )


async def _anthropic(http, model, messages, max_tokens, timeout) -> Completion:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    body = {
        "model": model.model,
        "messages": [m for m in messages if m["role"] != "system"],
        "max_tokens": max_tokens,
        **_temp(model, "temperature"),
        **model.extra_body,
    }
    if system:
        body["system"] = system
    r = await http.post(
        model.base_url.rstrip("/") + "/messages",
        headers={"x-api-key": model.api_key(), "anthropic-version": "2023-06-01"},
        json=body,
        timeout=timeout,
    )
    _raise_for_status(r, model)
    data = r.json()
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    usage = data.get("usage") or {}
    return Completion(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


async def _bedrock(http, model, messages, max_tokens, timeout) -> Completion:
    """Amazon Bedrock Converse API with a Bedrock API key (bearer token). An extra beyond the two APIs
    the assignment requires: on Bedrock, Claude models are served only through this API."""
    system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
    body = {
        "messages": [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages if m["role"] != "system"],
        "inferenceConfig": {"maxTokens": max_tokens, **_temp(model, "temperature")},
        **model.extra_body,
    }
    if system:
        body["system"] = system
    r = await http.post(
        f"{model.base_url.rstrip('/')}/model/{quote(model.model, safe='')}/converse",
        headers={"Authorization": f"Bearer {model.api_key()}"},
        json=body,
        timeout=timeout,
    )
    _raise_for_status(r, model)
    data = r.json()
    text = "".join(c.get("text", "") for c in data.get("output", {}).get("message", {}).get("content", []))
    usage = data.get("usage") or {}
    return Completion(text, usage.get("inputTokens", 0), usage.get("outputTokens", 0))


ADAPTERS = {"openai": _openai, "anthropic": _anthropic, "bedrock": _bedrock}


async def complete(
    http: httpx.AsyncClient, model: ModelConfig, messages: list[dict], max_tokens: int, timeout: float
) -> Completion:
    fn = ADAPTERS[model.api]
    try:
        return await fn(http, model, messages, max_tokens, timeout)
    except httpx.TimeoutException:
        raise ProviderTimeout(f"{model.id}: timed out after {timeout}s") from None
    except httpx.TransportError as e:
        raise ProviderError(f"{model.id}: connection failed ({type(e).__name__})") from None
    except ValueError:
        raise ProviderError(f"{model.id}: response was not valid JSON") from None
