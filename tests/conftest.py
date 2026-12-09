import dataclasses
import datetime as dt
from pathlib import Path

import pytest

from app.gateway.registry import ModelConfig
from app.settings import load_settings


def make_model(id="m1", rpm=1000, tpm=10_000_000, price=(1.0, 2.0), api="openai", key_env="TEST_KEY"):
    return ModelConfig(
        id=id, api=api, base_url=f"https://{id}.test/v1", api_key_env=key_env, model=f"{id}-model",
        price_per_million_tokens={"input": price[0], "output": price[1]},
        limits={"requests_per_minute": rpm, "tokens_per_minute": tpm},
    )


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    return dataclasses.replace(
        load_settings(), total_budget_usd=10.0, per_request_cap_usd=1.0, llm_timeout_s=5, max_retries=2,
        rate_limit_wait_s=5, as_of_date=dt.date(2026, 12, 8), selected_file=Path("does-not-exist.yaml"),
    )


async def no_sleep(_):
    return None
