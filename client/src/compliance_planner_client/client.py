"""Sync and async clients. Both retry only failures that can succeed later: 429, 502, 503, 504 and
network errors. Budget and validation errors are raised at once, because retrying cannot fix them
and every retry of /v1/plan costs money."""

import asyncio
import random
import time

import httpx

from .errors import BY_STATUS, BY_TYPE, PlannerConnectionError, PlannerError, PlannerTimeoutError, ServerError
from .models import PlanRequest, PlanResponse

RETRY_STATUS = {429, 502, 503, 504}
DEFAULT_URL = "http://localhost:8000"


def _error_from(r: httpx.Response) -> PlannerError:
    try:
        err = r.json().get("error") or {}
    except ValueError:
        err = {}
    message = err.get("message") or f"HTTP {r.status_code}"
    cls = BY_TYPE.get(err.get("type")) or BY_STATUS.get(r.status_code) or ServerError
    return cls(message, status=r.status_code, type=err.get("type"))


def _delay(attempt: int, r: httpx.Response | None, base: float) -> float:
    ra = r.headers.get("retry-after") if r is not None else None
    if ra and ra.replace(".", "", 1).isdigit():
        return min(float(ra), 60.0)
    return min(base * 2**attempt + random.uniform(0, base), 30.0)


def _payload(scenario: str, max_cost_usd: float | None) -> dict:
    return PlanRequest(scenario=scenario, max_cost_usd=max_cost_usd).model_dump(exclude_none=True)


class PlannerClient:
    """client = PlannerClient("http://localhost:8000"); result = client.plan("A broker wants ...")"""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 180.0, max_retries: int = 2,
                 backoff_s: float = 1.0, http: httpx.Client | None = None):
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout)
        self.max_retries, self.backoff_s = max_retries, backoff_s

    def plan(self, scenario: str, max_cost_usd: float | None = None) -> PlanResponse:
        payload = _payload(scenario, max_cost_usd)
        for attempt in range(self.max_retries + 1):
            r = None
            try:
                r = self._http.post("/v1/plan", json=payload)
                if r.status_code == 200:
                    return PlanResponse.model_validate(r.json())
                exc = _error_from(r)
            except httpx.TimeoutException:
                exc = PlannerTimeoutError("Request to the planner timed out")
            except httpx.TransportError as e:
                exc = PlannerConnectionError(f"Could not reach the planner: {e}")
            if attempt == self.max_retries or (r is not None and r.status_code not in RETRY_STATUS):
                raise exc
            time.sleep(_delay(attempt, r, self.backoff_s))
        raise AssertionError("unreachable")

    def health(self) -> dict:
        return self._http.get("/health").json()

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class AsyncPlannerClient:
    """async with AsyncPlannerClient() as c: result = await c.plan("...")"""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 180.0, max_retries: int = 2,
                 backoff_s: float = 1.0, http: httpx.AsyncClient | None = None):
        self._http = http or httpx.AsyncClient(base_url=base_url, timeout=timeout)
        self.max_retries, self.backoff_s = max_retries, backoff_s

    async def plan(self, scenario: str, max_cost_usd: float | None = None) -> PlanResponse:
        payload = _payload(scenario, max_cost_usd)
        for attempt in range(self.max_retries + 1):
            r = None
            try:
                r = await self._http.post("/v1/plan", json=payload)
                if r.status_code == 200:
                    return PlanResponse.model_validate(r.json())
                exc = _error_from(r)
            except httpx.TimeoutException:
                exc = PlannerTimeoutError("Request to the planner timed out")
            except httpx.TransportError as e:
                exc = PlannerConnectionError(f"Could not reach the planner: {e}")
            if attempt == self.max_retries or (r is not None and r.status_code not in RETRY_STATUS):
                raise exc
            await asyncio.sleep(_delay(attempt, r, self.backoff_s))
        raise AssertionError("unreachable")

    async def health(self) -> dict:
        return (await self._http.get("/health")).json()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.aclose()
