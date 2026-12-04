"""UTC clock and hour/day rollover tests."""

from datetime import datetime, timedelta, timezone

from flowertune_flexlora.time_clock import (
    FixedUtcClock,
    HourBoundaryTracker,
    build_clock_from_config,
    floor_to_utc_hour,
)


def test_floor_includes_date():
    dt = datetime(2024, 1, 27, 23, 45, tzinfo=timezone.utc)
    assert floor_to_utc_hour(dt) == datetime(2024, 1, 27, 23, 0, tzinfo=timezone.utc)


def test_hour_and_day_rollover():
    clock = FixedUtcClock("2024-01-27T23:30:00+00:00")
    tracker = HourBoundaryTracker(clock)
    assert tracker.check_hour_change() is True
    assert tracker.check_hour_change() is False

    clock.set("2024-01-28T00:10:00+00:00")
    assert tracker.check_hour_change() is True
    assert tracker.last_hour == datetime(2024, 1, 28, 0, 0, tzinfo=timezone.utc)


def test_fixed_clock_from_config():
    clock = build_clock_from_config(
        {
            "runtime.clock_mode": "fixed",
            "runtime.fixed_utc_timestamp": "2024-07-10T18:00:00+00:00",
        }
    )
    assert clock.format_hour() == "2024-07-10T18:00:00+00:00"
    clock.advance(timedelta(hours=1))
    assert clock.format_hour() == "2024-07-10T19:00:00+00:00"


def test_clock_does_not_claim_experiment_reproduction():
    # Documentation/contract: fixed clock is controlled time only.
    clock = FixedUtcClock("2024-01-27T10:00:00Z")
    assert clock.now().tzinfo == timezone.utc
