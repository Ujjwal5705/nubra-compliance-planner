"""The single door for every model call: budget -> rate limit -> adapter -> retry/fallback -> settle."""

import asyncio
import logging
import time
from pathlib import Path

import httpx
import yaml

from app.errors import ConfigError, ProviderFailure, ProviderRateLimited, ProviderTimeout
from app.gateway import adapters
from app.gateway.cost import CostMeter, RequestBudget
from app.gateway.rate_limiter import ModelLimiter
from app.gateway.registry import ModelConfig, load_models
from app.gateway.retry import with_retries_and_fallback
from app.settings import Settings

log = logging.getLogger(__name__)


def load_selection(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class Gateway:
    def __init__(self, models: dict[str, ModelConfig], settings: Settings, selection: dict | None = None,
                 meter: CostMeter | None = None, http: httpx.AsyncClient | None = None, sleep=asyncio.sleep):
        self.models = models
        self.settings = settings
        self.selection = selection or {}
        self.meter = meter or CostMeter(settings.total_budget_usd)
        self.http = http or httpx.AsyncClient(limits=httpx.Limits(max_connections=100))
        self.limiters = {
            m.id: ModelLimiter(m.limits.requests_per_minute, m.limits.tokens_per_minute) for m in models.values()
        }
        self.sleep = sleep
        self.cache: dict | None = None  # optimize turns this on so repeated identical calls are not paid twice
        # Circuit breaker: after CIRCUIT_FAILURES failures in a row across all requests, a model is skipped
        # for CIRCUIT_COOLDOWN_S. Counting across requests matters: 25 requests arriving together
        # would otherwise each retry a dead model on their own.
        self.down_until: dict[str, float] = {}
        self.fail_streak: dict[str, int] = {}
        self.clock = time.monotonic

    @classmethod
    def from_settings(cls, settings: Settings, **kw) -> "Gateway":
        return cls(load_models(settings.models_file), settings, load_selection(settings.selected_file), **kw)

    def chain(self, step: str, override: str | None = None) -> list[ModelConfig]:
        """Models to try for a step, in order. An override (used by optimize) means no fallback,
        so a combination is measured as itself. Ids the current models.yaml lacks are skipped,
        so an old selected.yaml still works after models are swapped."""
        if override:
            ids = [override]
        else:
            chosen = (self.selection.get("steps") or {}).get(step)
            fallbacks = (self.selection.get("fallbacks") or {}).get(step)
            ids = [chosen] if chosen else []
            ids += fallbacks if fallbacks is not None else list(self.models)
        ids = [i for i in dict.fromkeys(ids) if i in self.models]
        usable = [self.models[i] for i in ids if self.models[i].has_key()]
        if not usable:
            names = sorted({self.models[i].api_key_env for i in ids}) or ["(no model configured for this step)"]
            raise ConfigError(f"No usable model for step '{step}'. Set: {', '.join(names)}")
        # Models whose circuit is open go last: still a last resort, but other requests stop queuing on them.
        now = self.clock()
        return sorted(usable, key=lambda m: self.down_until.get(m.id, 0) > now)

    def record_failure(self, model: ModelConfig, error: Exception) -> None:
        self.fail_streak[model.id] = self.fail_streak.get(model.id, 0) + 1
        if self.fail_streak[model.id] >= self.settings.circuit_failures and self.down_until.get(model.id, 0) <= self.clock():
            self.trip(model, error)

    def trip(self, model: ModelConfig, error: Exception) -> None:
        """Skip a failing model for a while."""
        wait = max(self.settings.circuit_cooldown_s, getattr(error, "retry_after", None) or 0)
        self.down_until[model.id] = self.clock() + min(wait, 600)
        log.warning("circuit open for %s for %.0fs: %s", model.id, min(wait, 600), error)

    async def complete(self, req: RequestBudget, step: str, messages: list[dict], max_tokens: int,
                       override: str | None = None) -> str:
        prompt_tokens = adapters.estimate_tokens("".join(m["content"] for m in messages))
        bound_tokens = adapters.max_input_tokens(messages)
        key = (override, step, str(messages), max_tokens) if override and self.cache is not None else None
        if key in (self.cache or {}):
            # Cost still counts toward this answer's cost (that is what the combo costs), not toward the meter.
            hit = self.cache[key]
            req.spent += hit["cost_usd"]
            req.input_tokens += hit["input_tokens"]
            req.output_tokens += hit["output_tokens"]
            req.calls.append({k: v for k, v in hit.items() if k != "text"} | {"cached": True})
            return hit["text"]

        chain = self.chain(step, override)

        async def attempt(model: ModelConfig) -> str:
            if self.down_until.get(model.id, 0) > self.clock() and model is not chain[-1]:
                # The circuit opened while this request was already on its way: go to the fallback now.
                e = ProviderRateLimited(f"{model.id}: circuit open, skipped")
                e.retryable = False
                raise e
            # Worst case, not an estimate: overspend can't be undone, a too-cautious limiter only slows down.
            reserved = self.meter.reserve(req, model.cost(bound_tokens, max_tokens))
            info = {"step": step, "model": model.id}
            t0 = time.perf_counter()
            entry = None
            try:
                try:
                    entry = await asyncio.wait_for(
                        self.limiters[model.id].acquire(prompt_tokens + max_tokens), self.settings.rate_limit_wait_s
                    )
                except TimeoutError:
                    e = ProviderRateLimited(f"{model.id}: rate limit wait exceeded {self.settings.rate_limit_wait_s}s")
                    e.retryable = False  # waiting again on the same model would not help, go to the fallback
                    raise e from None
                c = await adapters.complete(self.http, model, messages, max_tokens,
                                            model.timeout_s or self.settings.llm_timeout_s)
            except ProviderTimeout as e:
                # The provider may have billed a call we gave up on: book the worst case.
                self.meter.settle(req, reserved, reserved, ok=False, **info)
                self.record_failure(model, e)
                raise
            except BaseException as e:
                self.meter.settle(req, reserved, 0.0, ok=False, **info)
                if entry is not None:
                    # Rejected or failed calls used no tokens: free them, or 87 rejected calls make our
                    # own limiter think the model is saturated for the next minute.
                    ModelLimiter.settle(entry, 0)
                if isinstance(e, ProviderFailure) and e.retryable:
                    self.record_failure(model, e)
                if isinstance(e, ProviderFailure):
                    log.info("attempt failed step=%s model=%s after %dms: %s", step, model.id,
                             (time.perf_counter() - t0) * 1000, e)
                raise
            ModelLimiter.settle(entry, c.input_tokens + c.output_tokens)
            self.down_until.pop(model.id, None)
            self.fail_streak[model.id] = 0
            self.meter.settle(req, reserved, model.cost(c.input_tokens, c.output_tokens), c.input_tokens,
                              c.output_tokens, ok=True, latency_ms=int((time.perf_counter() - t0) * 1000), **info)
            if key is not None:
                self.cache[key] = {**req.calls[-1], "text": c.text}
            return c.text

        return await with_retries_and_fallback(
            step, chain, attempt, self.settings.max_retries, sleep=self.sleep
        )

    async def aclose(self) -> None:
        await self.http.aclose()
