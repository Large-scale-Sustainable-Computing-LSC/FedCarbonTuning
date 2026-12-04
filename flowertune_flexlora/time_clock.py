"""Timezone-aware UTC clock abstraction for reactive carbon lookups.

Separates:
- physical execution duration (measured with a monotonic timer),
- carbon-trace timestamps (from this clock),
- future simulated scheduling time (not implemented in M1A).

A clock abstraction does **not** reproduce Jiang historical experiments or
thesis virtual-time scheduling by itself; callers must configure modes
explicitly and document the protocol separately.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Optional, Union


def ensure_utc(dt: datetime) -> datetime:
    """Return an aware UTC datetime; naive values are assumed UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def floor_to_utc_hour(dt: datetime) -> datetime:
    """Floor to the start of the UTC hour (date + hour)."""
    dt = ensure_utc(dt)
    return dt.replace(minute=0, second=0, microsecond=0)


def parse_utc_timestamp(value: Union[str, datetime]) -> datetime:
    """Parse ISO-8601 timestamps into aware UTC datetimes."""
    if isinstance(value, datetime):
        return ensure_utc(value)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return ensure_utc(dt)


class UtcClock(ABC):
    """Injectable clock used for carbon-trace timestamps."""

    @abstractmethod
    def now(self) -> datetime:
        """Current carbon-trace time as aware UTC datetime."""

    def hour_key(self, dt: Optional[datetime] = None) -> datetime:
        """UTC hour boundary including calendar date."""
        return floor_to_utc_hour(self.now() if dt is None else dt)

    def format_hour(self, dt: Optional[datetime] = None) -> str:
        """Format floored UTC hour as ``YYYY-MM-DDTHH:00:00+00:00``."""
        hour = self.hour_key(dt)
        return hour.strftime("%Y-%m-%dT%H:00:00+00:00")


class WallUtcClock(UtcClock):
    """System wall clock interpreted in UTC."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class FixedUtcClock(UtcClock):
    """Controlled timestamp for tests / explicit historical execution mode.

    Does not advance automatically. Callers may advance explicitly for tests.
    Physical training duration must still be measured separately.
    """

    def __init__(self, instant: Union[str, datetime]):
        self._instant = parse_utc_timestamp(instant)

    def now(self) -> datetime:
        return self._instant

    def set(self, instant: Union[str, datetime]) -> None:
        self._instant = parse_utc_timestamp(instant)

    def advance(self, delta: timedelta) -> None:
        self._instant = self._instant + delta


class HourBoundaryTracker:
    """Detect UTC hour-boundary changes including date rollover."""

    def __init__(self, clock: UtcClock):
        self.clock = clock
        self._last_hour: Optional[datetime] = None

    def check_hour_change(self) -> bool:
        current = self.clock.hour_key()
        if self._last_hour is None:
            self._last_hour = current
            return True
        if current != self._last_hour:
            self._last_hour = current
            return True
        return False

    @property
    def last_hour(self) -> Optional[datetime]:
        return self._last_hour


def build_clock_from_config(run_config: dict) -> UtcClock:
    """Build a clock from flattened Flower run config keys.

    Supported keys:
    - ``runtime.clock_mode`` / ``runtime-clock-mode``: ``wall`` (default) or ``fixed``
    - ``runtime.fixed_utc_timestamp`` / ``runtime-fixed-utc-timestamp``: ISO UTC
    """
    mode = str(
        run_config.get(
            "runtime.clock_mode",
            run_config.get("runtime-clock-mode", "wall"),
        )
    ).lower()
    if mode in ("wall", "system", "utc_wall"):
        return WallUtcClock()
    if mode in ("fixed", "historical", "controlled"):
        stamp = run_config.get(
            "runtime.fixed_utc_timestamp",
            run_config.get("runtime-fixed-utc-timestamp"),
        )
        if not stamp:
            raise ValueError(
                "runtime.clock_mode=fixed requires runtime.fixed_utc_timestamp"
            )
        return FixedUtcClock(stamp)
    raise ValueError(
        f"Unknown runtime.clock_mode={mode!r}; expected 'wall' or 'fixed'"
    )
