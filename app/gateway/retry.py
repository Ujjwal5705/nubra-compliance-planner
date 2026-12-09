"""Retry with exponential backoff and jitter, then fall back to the next model."""

import asyncio
import random

from app.errors import (
    BudgetExceeded,
    ProviderFailure,
    ProviderRateLimited,
    ProviderTimeout,
    RateLimited,
    UpstreamError,
    UpstreamTimeout,
)

MAX_BACKOFF_S = 30.0


def backoff_delay(attempt: int, retry_after: float | None = None) -> float:
    if retry_after is not None:
        return min(retry_after, MAX_BACKOFF_S)
    return min(2**attempt + random.random(), MAX_BACKOFF_S)  # jitter stops 25 requests retrying in lockstep


def final_error(step: str, failures: list[Exception]) -> Exception:
    detail = "; ".join(dict.fromkeys(str(f) for f in failures))  # unique, in order
    msg = f"Step '{step}' failed on every model: {detail}"
    if failures and all(isinstance(f, ProviderRateLimited) for f in failures):
        return RateLimited(msg)
    if failures and all(isinstance(f, ProviderTimeout) for f in failures):
        return UpstreamTimeout(msg)
    return UpstreamError(msg)


async def with_retries_and_fallback(step, models, attempt, max_retries: int, sleep=asyncio.sleep, on_down=None):
    """attempt(model) is one try. Budget errors are never retried: retrying cannot fix them.
    on_down(model, error) is told when a model used up its retries on a retryable failure."""
    failures: list[Exception] = []
    for model in models:
        for n in range(max_retries + 1):
            try:
                return await attempt(model)
            except BudgetExceeded:
                raise
            except ProviderFailure as e:
                failures.append(e)
                if not e.retryable or n == max_retries:
                    if e.retryable and on_down:
                        on_down(model, e)
                    break  # next model
                await sleep(backoff_delay(n, getattr(e, "retry_after", None)))
    raise final_error(step, failures)
