"""Hand-calculated fixed-power emissions spanning a UTC hour boundary."""

from datetime import datetime, timezone

import pytest

from flowertune_flexlora.emissions import (
    EmissionsAccountingError,
    FixedPowerEmissionTracker,
    energy_kwh,
    integrate_fixed_power_emissions,
    require_finite_nonnegative,
)
from flowertune_flexlora.time_clock import FixedUtcClock


def test_energy_formula():
    # 100 W * 3600 s = 0.1 kWh
    assert energy_kwh(100.0, 3600.0) == pytest.approx(0.1)


def test_hand_calculated_hour_boundary_integration():
    """Physical duration 1 hour starting 10:30 UTC.

    Segments:
    - 10:30–11:00 (1800 s) at 100 g/kWh
    - 11:00–11:30 (1800 s) at 200 g/kWh
    Power 100 W => each segment energy = 100*1800/3_600_000 = 0.05 kWh
    emissions = (0.05*100 + 0.05*200)/1000 = 0.015 kg
    """
    intensities = {
        datetime(2024, 1, 27, 10, 0, tzinfo=timezone.utc): 100.0,
        datetime(2024, 1, 27, 11, 0, tzinfo=timezone.utc): 200.0,
    }

    def lookup(hour):
        return intensities[hour]

    result = integrate_fixed_power_emissions(
        datetime(2024, 1, 27, 10, 30, tzinfo=timezone.utc),
        duration_seconds=3600.0,
        power_w=100.0,
        intensity_lookup=lookup,
    )
    assert result.accounting_mode == "fixed_power_estimate"
    assert result.duration_seconds == 3600.0
    assert result.assumed_power_W == 100.0
    assert result.estimated_energy_kWh == pytest.approx(0.1)
    assert result.estimated_emissions_kg == pytest.approx(0.015)
    assert len(result.segments) == 2


def test_tracker_clears_on_failure():
    clock = FixedUtcClock("2024-01-27T10:00:00+00:00")

    def lookup(_hour):
        return 100.0

    tracker = FixedPowerEmissionTracker(clock, lookup, assumed_power_w=100.0)
    tracker.start()
    result = tracker.stop(success=False)
    assert result is None
    assert tracker.last_result is None


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), -1.0, -0.01],
)
def test_require_finite_nonnegative_rejects_invalid(value):
    with pytest.raises(EmissionsAccountingError):
        require_finite_nonnegative(value, "power_W")


def test_zero_duration_allowed():
    assert energy_kwh(100.0, 0.0) == 0.0
    result = integrate_fixed_power_emissions(
        datetime(2024, 1, 27, 10, 0, tzinfo=timezone.utc),
        duration_seconds=0.0,
        power_w=100.0,
        intensity_lookup=lambda _h: 50.0,
    )
    assert result.estimated_emissions_kg == 0.0
    assert result.estimated_energy_kWh == 0.0


def test_negative_power_and_duration_rejected():
    with pytest.raises(EmissionsAccountingError):
        energy_kwh(-10.0, 1.0)
    with pytest.raises(EmissionsAccountingError):
        energy_kwh(10.0, -1.0)
    with pytest.raises(EmissionsAccountingError):
        integrate_fixed_power_emissions(
            datetime(2024, 1, 27, 10, 0, tzinfo=timezone.utc),
            duration_seconds=1.0,
            power_w=float("nan"),
            intensity_lookup=lambda _h: 1.0,
        )


def test_intensity_lookup_exception_clears_stale_success():
    clock = FixedUtcClock("2024-01-27T10:00:00+00:00")
    calls = {"n": 0}

    def lookup(_hour):
        calls["n"] += 1
        if calls["n"] == 1:
            return 100.0
        raise RuntimeError("trace missing")

    tracker = FixedPowerEmissionTracker(clock, lookup, assumed_power_w=100.0)
    tracker.start()
    ok = tracker.stop(success=True)
    assert ok is not None
    assert tracker.last_result is not None

    tracker.start()
    with pytest.raises(EmissionsAccountingError, match="Intensity lookup failed"):
        tracker.stop(success=True)
    assert tracker.last_result is None


def test_nan_intensity_rejected():
    with pytest.raises(EmissionsAccountingError):
        integrate_fixed_power_emissions(
            datetime(2024, 1, 27, 10, 0, tzinfo=timezone.utc),
            duration_seconds=10.0,
            power_w=100.0,
            intensity_lookup=lambda _h: float("nan"),
        )
