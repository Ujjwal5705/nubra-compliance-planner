"""Per-model RPM and TPM limits as sliding 60-second windows.

A token bucket that starts full lets through a full burst and then the refill, so close to
2x the limit in one minute. A sliding window never exceeds the limit in any 60 s window.
The service runs one asyncio process: code between awaits is atomic, so no lock is needed.
"""

import asyncio
import time
from collections import deque


SAFETY_MARGIN = 0.05  # providers count a call when it arrives, a little after we stamp it, so wait 5% longer


class SlidingWindow:
    def __init__(self, limit: float, window_s: float = 60.0, clock=time.monotonic, sleep=asyncio.sleep):
        self.limit, self.window = limit, window_s * (1 + SAFETY_MARGIN)
        self.clock, self.sleep = clock, sleep
        self.events: deque[list[float]] = deque()  # [timestamp, amount]

    def _used(self, now: float) -> float:
        while self.events and self.events[0][0] <= now - self.window:
            self.events.popleft()
        return sum(e[1] for e in self.events)

    def _wait_time(self, now: float, amount: float) -> float:
        excess = self._used(now) + amount - self.limit
        for ts, amt in self.events:
            excess -= amt
            if excess <= 0:
                return ts + self.window - now
        return self.window

    async def acquire(self, amount: float = 1.0) -> list[float]:
        """Wait until `amount` fits, record it, and return the entry so the caller can correct it later."""
        amount = min(amount, self.limit)  # a single call bigger than the limit still has to run eventually
        while True:
            now = self.clock()
            if self._used(now) + amount <= self.limit:
                entry = [now, amount]
                self.events.append(entry)
                return entry
            await self.sleep(max(self._wait_time(now, amount), 0.01))


class ModelLimiter:
    def __init__(self, rpm: int, tpm: int, **kw):
        self.requests = SlidingWindow(rpm, **kw)
        self.tokens = SlidingWindow(tpm, **kw)

    async def acquire(self, estimated_tokens: int) -> list[float]:
        await self.requests.acquire(1)
        return await self.tokens.acquire(estimated_tokens)

    @staticmethod
    def settle(token_entry: list[float], actual_tokens: int) -> None:
        """Replace the estimate with the real count so later calls see true TPM usage."""
        token_entry[1] = actual_tokens
