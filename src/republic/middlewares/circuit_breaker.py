"""Circuit breaker for logical provider calls."""

from __future__ import annotations

import logging
import time
from asyncio import CancelledError
from collections.abc import AsyncGenerator, Callable, Collection
from enum import StrEnum
from sys import float_info

from republic.errors import APIConnectionError, APIStatusError
from republic.events import CallEvent, Completed
from republic.providers import Call

from ._common import CircuitBreakerOpenError, applies_to, normalize_operations

__all__ = ["CircuitBreakerMiddleware", "CircuitState"]

logger = logging.getLogger(__name__)


class CircuitState(StrEnum):
    """The admission state of a circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerMiddleware:
    """Reject calls after repeated terminal failures and admit probes after a cooldown."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        success_threshold: int = 1,
        half_open_max_calls: int = 1,
        failure_predicate: Callable[[BaseException], bool] | None = None,
        on_state_change: Callable[[CircuitState, CircuitState], None] | None = None,
        operations: Collection[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.operations = normalize_operations(operations)
        for name, value in (
            ("failure_threshold", failure_threshold),
            ("success_threshold", success_threshold),
            ("half_open_max_calls", half_open_max_calls),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if (
            isinstance(recovery_timeout, bool)
            or not isinstance(recovery_timeout, (int, float))
            or not 0 < recovery_timeout <= float_info.max
        ):
            raise ValueError("recovery_timeout must be finite and > 0")

        self._failure_threshold = failure_threshold
        self._recovery_timeout = float(recovery_timeout)
        self._success_threshold = success_threshold
        self._half_open_max_calls = half_open_max_calls
        self._failure_predicate = _is_provider_failure if failure_predicate is None else failure_predicate
        self._on_state_change = on_state_change
        self._clock = clock

        self._state = CircuitState.CLOSED
        self._generation = 0
        self._failure_count = 0
        self._opened_at = 0.0
        self._half_open_in_flight = 0
        self._half_open_successes = 0

    @property
    def state(self) -> CircuitState:
        """The current state, advancing to half-open when the cooldown expires."""
        self._refresh_open_state()
        return self._state

    @property
    def failure_count(self) -> int:
        """The number of consecutive counted failures from the closed state."""
        return self._failure_count

    @property
    def retry_after(self) -> float:
        """Seconds remaining in the open cooldown, or zero if probes are eligible."""
        if self._state is not CircuitState.OPEN:
            return 0.0
        return max(0.0, self._recovery_timeout - (self._clock() - self._opened_at))

    def reset(self) -> None:
        """Close the circuit and discard the outcomes of calls already in flight."""
        self._transition(CircuitState.CLOSED)

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self.operations, call):
            async for event in call.stream():
                yield event
            return

        probe = self._admit()
        generation = self._generation
        completed = False
        try:
            async for event in call.stream():
                if isinstance(event, Completed):
                    completed = True
                yield event
        except (CancelledError, GeneratorExit):
            raise
        except BaseException as error:
            self._record_failure(error, generation)
            raise
        else:
            if completed and generation == self._generation:
                self._record_success()
        finally:
            # A transition cleared the counters; older probes no longer own slots.
            if probe and generation == self._generation:
                self._half_open_in_flight -= 1

    def _refresh_open_state(self) -> float:
        remaining = self.retry_after
        if self._state is CircuitState.OPEN and remaining == 0.0:
            self._transition(CircuitState.HALF_OPEN)
        return remaining

    def _admit(self) -> bool:
        remaining = self._refresh_open_state()
        if remaining > 0.0:
            raise CircuitBreakerOpenError("Circuit breaker is open", retry_after=remaining)
        if self._state is not CircuitState.HALF_OPEN:
            return False
        if self._half_open_in_flight >= self._half_open_max_calls:
            raise CircuitBreakerOpenError("Circuit breaker is half-open and probe capacity is full", retry_after=None)
        self._half_open_in_flight += 1
        return True

    def _record_failure(self, error: BaseException, generation: int) -> None:
        if generation != self._generation:
            return
        try:
            failed = self._failure_predicate(error)
        except Exception:
            logger.warning("Circuit breaker failure predicate raised an exception", exc_info=True)
            return
        if not failed or generation != self._generation:
            return
        if self._state is CircuitState.HALF_OPEN:
            self._transition(CircuitState.OPEN)
        else:
            self._failure_count += 1
            if self._failure_count >= self._failure_threshold:
                self._transition(CircuitState.OPEN)

    def _record_success(self) -> None:
        if self._state is CircuitState.HALF_OPEN:
            self._half_open_successes += 1
            if self._half_open_successes >= self._success_threshold:
                self._transition(CircuitState.CLOSED)
        else:
            self._failure_count = 0

    def _transition(self, new_state: CircuitState) -> None:
        old_state = self._state
        self._opened_at = self._clock() if new_state is CircuitState.OPEN else 0.0
        self._state = new_state
        self._generation += 1
        self._half_open_in_flight = 0
        self._half_open_successes = 0
        if new_state is CircuitState.CLOSED:
            self._failure_count = 0
        if old_state is not new_state and self._on_state_change is not None:
            try:
                self._on_state_change(old_state, new_state)
            except Exception:
                logger.warning("Circuit breaker state change callback failed", exc_info=True)


def _is_provider_failure(error: BaseException) -> bool:
    return isinstance(error, APIConnectionError) or (isinstance(error, APIStatusError) and error.status_code >= 500)
