"""Errors. PlannerError subclasses reach the API and map to {"error": {"type", "message"}}."""


class PlannerError(Exception):
    status = 500
    type = "internal_error"


class InvalidRequest(PlannerError):
    status, type = 422, "invalid_request"


class BudgetExceeded(PlannerError):
    status, type = 402, "budget_exceeded"


class TotalBudgetExceeded(BudgetExceeded):
    """The process-wide budget is spent. Unlike a per-request cap, no later request can succeed."""


class RateLimited(PlannerError):
    status, type = 429, "rate_limited"


class UpstreamTimeout(PlannerError):
    status, type = 504, "upstream_timeout"


class UpstreamError(PlannerError):
    status, type = 502, "upstream_error"


class ServiceUnavailable(PlannerError):
    status, type = 503, "service_unavailable"


class ConfigError(ServiceUnavailable):
    pass


# Provider-level failures. Never sent to users directly: the gateway retries, falls back,
# and finally turns them into one of the errors above.
class ProviderFailure(Exception):
    retryable = True


class ProviderRateLimited(ProviderFailure):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class ProviderTimeout(ProviderFailure):
    pass


class ProviderError(ProviderFailure):
    def __init__(self, msg: str, retryable: bool = True):
        super().__init__(msg)
        self.retryable = retryable
