"""Reserve the worst-case cost before a call, settle with the real cost after it.

Because the reservation happens before any money is spent, and the check plus the booking run
together under one lock, 25 parallel requests can never all see "enough budget" at once.
"""

import threading
from dataclasses import dataclass, field

from app.errors import BudgetExceeded, TotalBudgetExceeded


@dataclass
class RequestBudget:
    cap: float
    spent: float = 0.0
    reserved: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[dict] = field(default_factory=list)  # one entry per settled attempt


class CostMeter:
    def __init__(self, total_budget: float):
        self.total_budget = total_budget
        self.spent = 0.0
        self.reserved = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = threading.Lock()  # asyncio alone would do, but eval tools may call from threads

    def remaining(self) -> float:
        with self._lock:
            return self.total_budget - self.spent - self.reserved

    def reserve(self, req: RequestBudget, amount: float) -> float:
        with self._lock:
            if self.spent + self.reserved + amount > self.total_budget + 1e-12:
                left = self.total_budget - self.spent - self.reserved
                raise TotalBudgetExceeded(f"Total budget ${self.total_budget:.4f} would be exceeded (${left:.4f} left)")
            if req.spent + req.reserved + amount > req.cap + 1e-12:
                raise BudgetExceeded(
                    f"Per-request cap ${req.cap:.4f} would be exceeded "
                    f"(spent ${req.spent:.4f}, next call may cost up to ${amount:.4f})"
                )
            self.reserved += amount
            req.reserved += amount
            return amount

    def settle(self, req: RequestBudget, reserved: float, actual: float, input_tokens: int = 0,
               output_tokens: int = 0, **call_info) -> None:
        # The real cost is booked even if it beats the estimate: the money is spent either way.
        with self._lock:
            self.reserved -= reserved
            req.reserved -= reserved
            self.spent += actual
            req.spent += actual
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            req.input_tokens += input_tokens
            req.output_tokens += output_tokens
            req.calls.append({"cost_usd": actual, "input_tokens": input_tokens,
                              "output_tokens": output_tokens, **call_info})
