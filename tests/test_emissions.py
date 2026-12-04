"""Hand-calculated fixed-power emissions spanning a UTC hour boundary."""

from datetime import datetime, timezone

import pytest

from flowertune_flexlora.emissions import (
    FixedPowerEmissionTracker,
    energy_kwh,
    integrate_fixed_power_emissions,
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
