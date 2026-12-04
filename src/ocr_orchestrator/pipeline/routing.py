"""Per-backend circuit breaker supporting local-first routing and authorized failover."""

from __future__ import annotations

import time
from typing import Literal

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Thread-safe-enough single-coordinator circuit breaker keyed on monotonic clock."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_s: float = 60.0) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_s = max(0.1, cooldown_s)
        self._consecutive_failures = 0
        self._state: CircuitState = "closed"
        self._open_until = 0.0
        self._half_open_probe_in_flight = False

    @property
    def state(self) -> CircuitState:
        if self._state == "open" and time.monotonic() >= self._open_until:
            return "half_open"
        return self._state

    def allow_request(self) -> bool:
        cur = self.state
        if cur == "closed":
            return True
        if cur == "half_open":
            if self._half_open_probe_in_flight:
                return False
            self._state = "half_open"
            self._half_open_probe_in_flight = True
            return True
        return False

    def release_probe(self) -> None:
        """Release an unused half-open probe reservation (e.g. local pre-submit abort)."""
        if self._state == "half_open":
            self._half_open_probe_in_flight = False

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._state = "closed"
        self._open_until = 0.0
        self._half_open_probe_in_flight = False

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        self._half_open_probe_in_flight = False
        if self._state == "half_open" or self._consecutive_failures >= self._failure_threshold:
            self._state = "open"
            self._open_until = time.monotonic() + self._cooldown_s
