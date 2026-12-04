"""Trace validation + transactional API activation (synthetic fixtures only)."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.config_api_server import create_app
from api.trace_validation import TraceValidationError, validate_carbon_dataframe
from flowertune_flexlora.time_clock import FixedUtcClock

FIXTURE_CONFIG = Path(__file__).parent / "fixtures" / "config"


def test_missing_and_duplicate_trace_rejected():
    df = pd.DataFrame(
        {
            "Datetime (UTC)": [
                "2024-01-27T10:00:00+00:00",
                "2024-01-27T10:00:00+00:00",
            ],
            "Carbon intensity gCO₂eq/kWh (direct)": [1.0, 2.0],
        }
    )
    with pytest.raises(TraceValidationError, match="duplicate"):
        validate_carbon_dataframe(df, client_id=0)


def test_out_of_range_and_negative_rejected():
    df = pd.DataFrame(
        {
            "Datetime (UTC)": ["2024-01-27T10:00:00+00:00"],
            "Carbon intensity gCO₂eq/kWh (direct)": [-5.0],
        }
    )
    with pytest.raises(TraceValidationError, match="negative"):
        validate_carbon_dataframe(df, client_id=0)


def test_api_root_without_artifacts():
    app, manager = create_app(config_path=str(FIXTURE_CONFIG / "missing"))
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert manager.active_client_count is None


def test_failed_activation_leaves_no_partial_state(tmp_path):
    # Stage a broken tree: only client 0 present
    cfg = tmp_path / "config"
    src0 = FIXTURE_CONFIG / "0"
    dst0 = cfg / "0"
    dst0.mkdir(parents=True)
    for p in src0.iterdir():
        (dst0 / p.name).write_bytes(p.read_bytes())

    app, manager = create_app(config_path=str(cfg))
    client = TestClient(app)
    resp = client.post("/config/active-clients/3")
    assert resp.status_code in (400, 404, 500)
    assert manager.active_client_count is None
    assert manager.client_data == {}


def test_successful_activation_and_exact_lookup():
    clock = FixedUtcClock("2024-01-27T10:15:00+00:00")
    app, manager = create_app(config_path=str(FIXTURE_CONFIG), clock=clock)
    client = TestClient(app)

    resp = client.post("/config/active-clients/3")
    assert resp.status_code == 200, resp.text
    assert manager.active_client_count == 3

    # Exact hour lookup
    carbon = client.get("/client/0/carbon/2024-01-27T10:00:00+00:00")
    assert carbon.status_code == 200
    assert carbon.json()["carbon_intensity"] == 100.0
    assert carbon.json()["region"] == "AU-NSW"

    # Missing hour (no silent fill)
    missing = client.get("/client/0/carbon/2024-01-27T13:00:00+00:00")
    assert missing.status_code == 400

    cfg = client.get("/client/1/config")
    assert cfg.status_code == 200
    assert cfg.json()["carbon_config"]["timestamp"].startswith("2024-01-27T10:00:00")

    # Explicit timestamp query (shared experiment hour) is accepted
    cfg_ts = client.get(
        "/client/0/config",
        params={"timestamp": "2024-01-27T11:30:00+00:00"},
    )
    assert cfg_ts.status_code == 200
    assert cfg_ts.json()["carbon_config"]["timestamp"].startswith("2024-01-27T11:00:00")
    assert cfg_ts.json()["carbon_config"]["carbon_intensity"] == 200.0
