"""Load and validate config/models.yaml. Keys are read from the environment only at call time."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from app.errors import ConfigError


class Price(BaseModel):
    input: float = Field(ge=0)
    output: float = Field(ge=0)


class Limits(BaseModel):
    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)


class ModelConfig(BaseModel):
    id: str
    api: Literal["openai", "anthropic", "bedrock"]  # bedrock = Converse API, an extra
    base_url: str
    api_key_env: str
    model: str
    price_per_million_tokens: Price
    limits: Limits
    timeout_s: float | None = None  # optional, falls back to LLM_TIMEOUT_S
    extra_body: dict = {}  # optional, merged into every request body (e.g. reasoning_effort)
    temperature: float | None = 0.0  # optional, null = do not send it (some models reject the field)
    max_tokens_field: str = "max_tokens"  # optional, OpenAI GPT-5 models want max_completion_tokens

    def has_key(self) -> bool:
        return bool(os.getenv(self.api_key_env))

    def api_key(self) -> str:
        key = os.getenv(self.api_key_env)
        if not key:
            raise ConfigError(f"Environment variable {self.api_key_env} is not set (model '{self.id}')")
        return key

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        p = self.price_per_million_tokens
        return (input_tokens * p.input + output_tokens * p.output) / 1_000_000

    @property
    def blended_price(self) -> float:
        """Rough price per million tokens for sorting, using a 4:1 input:output mix (RAG prompts are long)."""
        p = self.price_per_million_tokens
        return 0.8 * p.input + 0.2 * p.output


def load_models(path: Path) -> dict[str, ModelConfig]:
    if not path.exists():
        raise ConfigError(f"Model config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models: dict[str, ModelConfig] = {}
    for i, entry in enumerate(raw.get("models") or []):
        name = entry.get("id", f"#{i + 1}") if isinstance(entry, dict) else f"#{i + 1}"
        try:
            m = ModelConfig(**entry)
        except (ValidationError, TypeError) as e:
            raise ConfigError(f"Bad entry '{name}' in {path}: {e}") from None
        if m.id in models:
            raise ConfigError(f"Duplicate model id '{m.id}' in {path}")
        models[m.id] = m
    if not models:
        raise ConfigError(f"No models defined in {path}")
    return models
