"""Everything tunable comes from environment variables (see .env.example)."""

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    total_budget_usd: float
    per_request_cap_usd: float
    llm_timeout_s: float
    max_retries: int
    rate_limit_wait_s: float
    circuit_cooldown_s: float
    circuit_failures: int
    as_of_date: dt.date
    models_file: Path
    selected_file: Path
    pipeline_file: Path
    supersession_file: Path
    index_dir: Path
    prompts_dir: Path


def load_settings() -> Settings:
    env = os.getenv
    as_of = env("AS_OF_DATE") or ""
    return Settings(
        total_budget_usd=float(env("TOTAL_BUDGET_USD", "5.0")),
        per_request_cap_usd=float(env("PER_REQUEST_CAP_USD", "0.50")),
        llm_timeout_s=float(env("LLM_TIMEOUT_S", "30")),
        max_retries=int(env("MAX_RETRIES", "3")),
        rate_limit_wait_s=float(env("RATE_LIMIT_WAIT_S", "120")),
        circuit_cooldown_s=float(env("CIRCUIT_COOLDOWN_S", "60")),
        circuit_failures=int(env("CIRCUIT_FAILURES", "3")),
        as_of_date=dt.date.fromisoformat(as_of) if as_of else dt.date.today(),
        models_file=Path(env("MODELS_FILE", "config/models.yaml")),
        selected_file=Path(env("SELECTED_FILE", "config/selected.yaml")),
        pipeline_file=Path(env("PIPELINE_FILE", "config/pipeline.yaml")),
        supersession_file=Path(env("SUPERSESSION_FILE", "data/supersession.yaml")),
        index_dir=Path(env("INDEX_DIR", "data/index")),
        prompts_dir=Path(env("PROMPTS_DIR", "app/pipeline/prompts")),
    )
