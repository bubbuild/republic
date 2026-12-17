"""Seeded chaos injection middleware for provider resilience and TCK testing."""

from __future__ import annotations

import asyncio
import math
import random
import secrets
from collections.abc import AsyncGenerator, Callable, Collection, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from republic.errors import APIConnectionError, APIStatusError, APITimeoutError, StreamIncompleteError
from republic.events import CallEvent, Retry
from republic.middlewares._common import applies_to, normalize_operations
from republic.providers import Call

__all__ = ["ChaosMiddleware", "ChaosStats"]

FaultFactory = Callable[[random.Random, Call], BaseException]


@dataclass(frozen=True)
class ChaosStats:
    """Counts of calls observed and chaos actions injected by a ``ChaosMiddleware``."""

    calls: int = 0
    injected_errors: int = 0
    injected_stream_errors: int = 0
    truncated_streams: int = 0
    injected_delays: int = 0


def _validate_ratio(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number between 0.0 and 1.0")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0")
    return float(value)


def _validate_delay_range(delay_range: tuple[float, float]) -> tuple[float, float]:
    if len(delay_range) != 2:
        raise ValueError("delay_range must be a (min_delay, max_delay) pair")
    low, high = delay_range
    for label, bound in (("delay_range[0]", low), ("delay_range[1]", high)):
        if isinstance(bound, bool) or not isinstance(bound, (int, float)) or not math.isfinite(bound) or bound < 0:
            raise ValueError(f"{label} must be a finite nonnegative number")
    if low > high:
        raise ValueError("delay_range[0] must be <= delay_range[1]")
    return float(low), float(high)


def _default_faults(seed: int | str | bytes) -> tuple[FaultFactory, ...]:
    return (
        lambda _rng, _call: APIStatusError(429, f"Rate limited by chaos (seed={seed})", headers={"retry-after": "1"}),
        lambda _rng, _call: APIStatusError(503, f"Service unavailable by chaos (seed={seed})"),
        lambda _rng, _call: APIConnectionError(f"Connection reset by chaos (seed={seed})"),
        lambda _rng, _call: APITimeoutError(f"Request timed out by chaos (seed={seed})"),
    )


def _default_stream_faults(seed: int | str | bytes) -> tuple[FaultFactory, ...]:
    return (
        lambda _rng, _call: StreamIncompleteError(f"Stream interrupted by chaos (seed={seed})"),
        lambda _rng, _call: APIConnectionError(f"Stream connection reset by chaos (seed={seed})"),
        lambda _rng, _call: APITimeoutError(f"Stream read timed out by chaos (seed={seed})"),
    )


class ChaosMiddleware:
    """Inject reproducible, seeded provider faults, delays, and stream truncations."""

    def __init__(
        self,
        *,
        seed: int | str | bytes | None = None,
        error_ratio: float = 0.0,
        stream_error_ratio: float = 0.0,
        truncate_ratio: float = 0.0,
        delay_ratio: float = 0.0,
        delay_range: tuple[float, float] = (0.05, 0.25),
        faults: Sequence[FaultFactory] | None = None,
        stream_faults: Sequence[FaultFactory] | None = None,
        operations: Collection[str] | None = None,
    ) -> None:
        self.error_ratio = _validate_ratio("error_ratio", error_ratio)
        self.stream_error_ratio = _validate_ratio("stream_error_ratio", stream_error_ratio)
        self.truncate_ratio = _validate_ratio("truncate_ratio", truncate_ratio)
        self.delay_ratio = _validate_ratio("delay_ratio", delay_ratio)
        self.delay_range = _validate_delay_range(delay_range)
        self.operations = normalize_operations(operations)

        self._seed: int | str | bytes = secrets.randbits(64) if seed is None else seed
        if faults is not None:
            fault_tuple = tuple(faults)
            if not fault_tuple:
                raise ValueError("faults must not be empty")
            self._faults = fault_tuple
        else:
            self._faults = _default_faults(self._seed)

        if stream_faults is not None:
            stream_fault_tuple = tuple(stream_faults)
            if not stream_fault_tuple:
                raise ValueError("stream_faults must not be empty")
            self._stream_faults = stream_fault_tuple
        else:
            self._stream_faults = _default_stream_faults(self._seed)

        self._rng = random.Random(self._seed)  # noqa: S311 - seeded chaos PRNG, not cryptography
        self._calls = 0
        self._injected_errors = 0
        self._injected_stream_errors = 0
        self._truncated_streams = 0
        self._injected_delays = 0

    @property
    def seed(self) -> int | str | bytes:
        """The seed controlling this middleware's isolated PRNG."""
        return self._seed

    @property
    def stats(self) -> ChaosStats:
        """Snapshot of observed calls and injected chaos actions."""
        return ChaosStats(
            calls=self._calls,
            injected_errors=self._injected_errors,
            injected_stream_errors=self._injected_stream_errors,
            truncated_streams=self._truncated_streams,
            injected_delays=self._injected_delays,
        )

    def reset(self) -> None:
        """Re-seed the internal PRNG and clear stats to replay the exact fault schedule."""
        self._rng = random.Random(self._seed)  # noqa: S311 - seeded chaos PRNG, not cryptography
        self._calls = 0
        self._injected_errors = 0
        self._injected_stream_errors = 0
        self._truncated_streams = 0
        self._injected_delays = 0

    def _roll(self, ratio: float) -> bool:
        if ratio <= 0.0:
            return False
        if ratio >= 1.0:
            return True
        return self._rng.random() < ratio

    async def _maybe_delay(self) -> None:
        if not self._roll(self.delay_ratio):
            return
        low, high = self.delay_range
        delay = low if low == high else self._rng.uniform(low, high)
        self._injected_delays += 1
        await asyncio.sleep(delay)

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self.operations, call):
            async for event in call.stream():
                yield event
            return

        self._calls += 1
        await self._maybe_delay()
        if self._roll(self.error_ratio):
            factory = self._rng.choice(self._faults)
            self._injected_errors += 1
            raise factory(self._rng, call)

        async with aclosing(call.stream()) as events:
            async for event in events:
                if call.operation == "stream" and not isinstance(event, Retry):
                    await self._maybe_delay()
                    if self._roll(self.stream_error_ratio):
                        factory = self._rng.choice(self._stream_faults)
                        self._injected_stream_errors += 1
                        raise factory(self._rng, call)
                    if self._roll(self.truncate_ratio):
                        self._truncated_streams += 1
                        return
                yield event
