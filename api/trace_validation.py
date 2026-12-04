"""Carbon-trace validation without silent future fill or extrapolation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional, Sequence, Tuple

import pandas as pd

UTC_COL = "Datetime (UTC)"
INTENSITY_COL = "Carbon intensity gCO₂eq/kWh (direct)"


class TraceValidationError(ValueError):
    """Raised when a carbon trace fails validation."""


def _ensure_utc_series(series: pd.Series) -> pd.Series:
    converted = pd.to_datetime(series, utc=True, errors="coerce")
    if converted.isna().any():
        bad = series[converted.isna()].head(5).tolist()
        raise TraceValidationError(f"Non-parseable UTC timestamps (examples): {bad}")
    return converted


def validate_carbon_dataframe(
    df: pd.DataFrame,
    *,
    client_id: Optional[int] = None,
    require_coverage: Optional[Tuple[datetime, datetime]] = None,
) -> pd.DataFrame:
    """Validate and normalize a carbon intensity dataframe.

    Checks:
    - required columns
    - UTC-aware timestamps
    - no duplicate hour stamps
    - no missing intensity values
    - finite nonnegative intensities
    - optional requested coverage inclusive of hour bounds
    """
    label = f"client {client_id}" if client_id is not None else "trace"
    if UTC_COL not in df.columns:
        raise TraceValidationError(f"{label}: missing column {UTC_COL!r}")
    if INTENSITY_COL not in df.columns:
        raise TraceValidationError(f"{label}: missing column {INTENSITY_COL!r}")

    out = df.copy()
    out[UTC_COL] = _ensure_utc_series(out[UTC_COL])
    # Floor to hour for consistent lookups
    out[UTC_COL] = out[UTC_COL].dt.floor("h")

    if out[UTC_COL].duplicated().any():
        dups = out.loc[out[UTC_COL].duplicated(), UTC_COL].head(5).tolist()
        raise TraceValidationError(f"{label}: duplicate UTC hours (examples): {dups}")

    intensity = pd.to_numeric(out[INTENSITY_COL], errors="coerce")
    if intensity.isna().any():
        raise TraceValidationError(f"{label}: missing/non-numeric intensity values")
    if (intensity < 0).any():
        raise TraceValidationError(f"{label}: negative intensity values are not allowed")
    if (~intensity.apply(lambda x: float(x) == float(x) and abs(x) != float("inf"))).any():
        raise TraceValidationError(f"{label}: non-finite intensity values are not allowed")

    out[INTENSITY_COL] = intensity.astype(float)
    out = out.sort_values(UTC_COL).reset_index(drop=True)

    if require_coverage is not None:
        start, end = require_coverage
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        start = pd.Timestamp(start).floor("h")
        end = pd.Timestamp(end).floor("h")
        available = set(out[UTC_COL].tolist())
        needed = pd.date_range(start, end, freq="h", inclusive="both", tz="UTC")
        missing = [ts for ts in needed if ts not in available]
        if missing:
            raise TraceValidationError(
                f"{label}: missing coverage for {len(missing)} hour(s); "
                f"first missing={missing[0]}"
            )

    return out


def lookup_intensity_exact(df: pd.DataFrame, hour_utc: datetime) -> float:
    """Exact-hour lookup; does not fill from neighbours or future observations."""
    if hour_utc.tzinfo is None:
        hour_utc = hour_utc.replace(tzinfo=timezone.utc)
    else:
        hour_utc = hour_utc.astimezone(timezone.utc)
    target = pd.Timestamp(hour_utc).floor("h")
    match = df[df[UTC_COL] == target]
    if match.empty:
        raise TraceValidationError(
            f"No carbon intensity for exact UTC hour {target.isoformat()}"
        )
    value = float(match.iloc[0][INTENSITY_COL])
    if value != value or value < 0 or abs(value) == float("inf"):
        raise TraceValidationError(f"Invalid intensity {value} at {target.isoformat()}")
    return value
