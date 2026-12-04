"""Fixed-power carbon accounting for reactive client rounds.

Default assumption: ``assumed_power_W = 100`` labelled ``fixed_power_estimate``.

Accounting boundary for the current client ``fit`` path:
- **Includes** local training and local evaluation wall time inside ``fit``.
- **Excludes** server aggregation, communication, and other idle costs.

Physical duration is measured independently of carbon-trace timestamps.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

from flowertune_flexlora.time_clock import UtcClock, ensure_utc, floor_to_utc_hour


IntensityLookup = Callable[[datetime], float]


class EmissionsAccountingError(RuntimeError):
    """Raised when emissions cannot be computed safely."""


@dataclass
class EmissionSegment:
    start_utc: str
    end_utc: str
    duration_seconds: float
    intensity_g_per_kWh: float
    segment_energy_kWh: float
    segment_emissions_kg: float


@dataclass
class EmissionsResult:
    duration_seconds: float
    assumed_power_W: float
    estimated_energy_kWh: float
    estimated_emissions_kg: float
    accounting_mode: str = "fixed_power_estimate"
    accounting_boundary: str = (
        "client_fit_includes_train_and_local_eval;"
        "excludes_server_communication_and_idle"
    )
    carbon_trace_start_utc: str = ""
    carbon_trace_end_utc: str = ""
    segments: List[EmissionSegment] = field(default_factory=list)
    completed: bool = True

    def as_metrics(self) -> Dict[str, float]:
        return {
            "duration_seconds": float(self.duration_seconds),
            "assumed_power_W": float(self.assumed_power_W),
            "estimated_energy_kWh": float(self.estimated_energy_kWh),
            "estimated_emissions_kg": float(self.estimated_emissions_kg),
            "carbon_emissions_kg": float(self.estimated_emissions_kg),
        }

    def to_dict(self) -> dict:
        payload = asdict(self)
        return payload


def energy_kwh(power_w: float, duration_seconds: float) -> float:
    """``energy_kWh = power_W * duration_seconds / 3_600_000``."""
    if power_w < 0 or duration_seconds < 0:
        raise EmissionsAccountingError(
            f"power_W and duration_seconds must be nonnegative "
            f"(got {power_w}, {duration_seconds})"
        )
    return power_w * duration_seconds / 3_600_000.0


def integrate_fixed_power_emissions(
    start_utc: datetime,
    duration_seconds: float,
    power_w: float,
    intensity_lookup: IntensityLookup,
) -> EmissionsResult:
    """Integrate emissions over UTC hour boundaries for a physical duration.

    Carbon timeline starts at ``start_utc`` and spans ``duration_seconds``
    forward on the trace timeline (not wall-clock waiting).
    """
    start_utc = ensure_utc(start_utc)
    if duration_seconds < 0:
        raise EmissionsAccountingError("duration_seconds must be nonnegative")
    if power_w < 0:
        raise EmissionsAccountingError("assumed_power_W must be nonnegative")

    end_utc = start_utc + timedelta(seconds=duration_seconds)
    total_energy = energy_kwh(power_w, duration_seconds)

    segments: List[EmissionSegment] = []
    emissions_kg = 0.0
    cursor = start_utc

    while cursor < end_utc - timedelta(microseconds=0):
        hour_start = floor_to_utc_hour(cursor)
        next_hour = hour_start + timedelta(hours=1)
        segment_end = min(end_utc, next_hour)
        seg_seconds = (segment_end - cursor).total_seconds()
        if seg_seconds <= 0:
            break
        intensity = float(intensity_lookup(hour_start))
        if not _finite_nonnegative(intensity):
            raise EmissionsAccountingError(
                f"Invalid carbon intensity {intensity} at {hour_start.isoformat()}"
            )
        seg_energy = energy_kwh(power_w, seg_seconds)
        seg_emissions_kg = (seg_energy * intensity) / 1000.0
        emissions_kg += seg_emissions_kg
        segments.append(
            EmissionSegment(
                start_utc=cursor.isoformat(),
                end_utc=segment_end.isoformat(),
                duration_seconds=seg_seconds,
                intensity_g_per_kWh=intensity,
                segment_energy_kWh=seg_energy,
                segment_emissions_kg=seg_emissions_kg,
            )
        )
        cursor = segment_end

    return EmissionsResult(
        duration_seconds=float(duration_seconds),
        assumed_power_W=float(power_w),
        estimated_energy_kWh=float(total_energy),
        estimated_emissions_kg=float(emissions_kg),
        carbon_trace_start_utc=start_utc.isoformat(),
        carbon_trace_end_utc=end_utc.isoformat(),
        segments=segments,
        completed=True,
    )


def _finite_nonnegative(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf")) and value >= 0.0


class FixedPowerEmissionTracker:
    """Context-style tracker with exception-safe cleanup.

    Failed / partial rounds must not be reported as successful completions.
    """

    DEFAULT_POWER_W = 100.0

    def __init__(
        self,
        clock: UtcClock,
        intensity_lookup: IntensityLookup,
        assumed_power_w: float = DEFAULT_POWER_W,
        enabled: bool = True,
    ):
        self.clock = clock
        self.intensity_lookup = intensity_lookup
        self.assumed_power_w = float(assumed_power_w)
        self.enabled = enabled
        self._mono_start: Optional[float] = None
        self._trace_start: Optional[datetime] = None
        self._active = False
        self.last_result: Optional[EmissionsResult] = None

    def start(self) -> bool:
        if not self.enabled:
            return False
        self._mono_start = time.perf_counter()
        self._trace_start = self.clock.now()
        self._active = True
        self.last_result = None
        return True

    def stop(self, *, success: bool = True) -> Optional[EmissionsResult]:
        """Stop tracking.

        If ``success`` is False or the tracker was not active, clears state and
        returns None (does not record a completed client-round).
        """
        if not self._active or self._mono_start is None or self._trace_start is None:
            self.clear_active()
            return None
        duration = time.perf_counter() - self._mono_start
        trace_start = self._trace_start
        self.clear_active()
        if not success:
            self.last_result = None
            return None
        result = integrate_fixed_power_emissions(
            trace_start,
            duration,
            self.assumed_power_w,
            self.intensity_lookup,
        )
        self.last_result = result
        return result

    def clear_active(self) -> None:
        self._mono_start = None
        self._trace_start = None
        self._active = False

    def __enter__(self) -> "FixedPowerEmissionTracker":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Exceptions => unsuccessful; clear without recording completion
        self.stop(success=exc_type is None)
