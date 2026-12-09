"""One exception per kind of failure, so callers can catch exactly what they can handle."""


class PlannerError(Exception):
    """Base class. status is the HTTP status (None for network failures), type the service's error.type."""

    def __init__(self, message: str, status: int | None = None, type: str | None = None):
        super().__init__(message)
        self.message, self.status, self.type = message, status, type


class InvalidRequestError(PlannerError):
    """422: bad input. Fix the request, retrying will not help."""


class BudgetExceededError(PlannerError):
    """402: the per-request cap or the service's total budget would be crossed. Never retried."""


class RateLimitedError(PlannerError):
    """429: every model is rate limited. Retried with backoff."""


class PlannerTimeoutError(PlannerError):
    """504 from the service, or the HTTP call itself timed out."""


class PlannerConnectionError(PlannerError):
    """The service could not be reached."""


class ServerError(PlannerError):
    """500, 502, 503: the service or its model providers failed."""


BY_TYPE = {
    "invalid_request": InvalidRequestError,
    "budget_exceeded": BudgetExceededError,
    "rate_limited": RateLimitedError,
    "upstream_timeout": PlannerTimeoutError,
}
BY_STATUS = {400: InvalidRequestError, 402: BudgetExceededError, 422: InvalidRequestError,
             429: RateLimitedError, 504: PlannerTimeoutError}
