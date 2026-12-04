"""API-client integration: shared experiment timestamp on real request path.

Uses a historical fixture date different from today's wall clock. Exercises
ConfigAPIClient request building (URL + params) against the FastAPI TestClient
ASGI transport — not a live Flower simulation.
"""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.api_client_integration import CarbonAwareRankManager, ConfigAPIClient
from api.config_api_server import create_app
from flowertune_flexlora.time_clock import FixedUtcClock, WallUtcClock

FIXTURE_CONFIG = Path(__file__).parent / "fixtures" / "config"
HISTORICAL = "2024-01-27T10:00:00+00:00"
# Deliberately not "today" — fixture CI at this hour is 100.0 for client 0
assert HISTORICAL[:10] != datetime.now(timezone.utc).date().isoformat()


@pytest.fixture
def api_app():
    # Server uses wall clock; clients must pass explicit experiment timestamp
    app, manager = create_app(config_path=str(FIXTURE_CONFIG), clock=WallUtcClock())
    with TestClient(app) as client:
        resp = client.post("/config/active-clients/3")
        assert resp.status_code == 200, resp.text
        yield client, manager


def _asgi_session_get(test_client):
    def fake_get(url, params=None, **kwargs):
        path = url
        if "://" in url:
            path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        return test_client.get(path, params=params)

    return fake_get


def _make_client(test_client, *, carbon_aware: bool, clock) -> ConfigAPIClient:
    """Construct ConfigAPIClient with ASGI-backed session (real request path)."""
    asgi_get = _asgi_session_get(test_client)

    def session_factory():
        class _S:
            get = staticmethod(asgi_get)

        return _S()

    with patch.object(ConfigAPIClient, "test_api_connection", return_value=True), patch.object(
        ConfigAPIClient, "_get_num_clients_from_api", return_value=3
    ), patch("api.api_client_integration.requests.Session", side_effect=session_factory):
        api = ConfigAPIClient(
            api_base_url="http://testserver",
            carbon_aware_enabled=carbon_aware,
            clock=clock,
        )
    # Ensure subsequent calls also use ASGI routing
    api.session.get = asgi_get
    return api


def test_config_endpoint_honours_explicit_historical_timestamp(api_app):
    client, _manager = api_app
    today_hour = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00:00+00:00")
    # Wall-clock lookup for "today" is outside fixture range
    missing = client.get("/client/0/config", params={"timestamp": today_hour})
    assert missing.status_code == 400

    ok = client.get("/client/0/config", params={"timestamp": HISTORICAL})
    assert ok.status_code == 200
    body = ok.json()["carbon_config"]
    assert body["timestamp"].startswith("2024-01-27T10:00:00")
    assert body["carbon_intensity"] == 100.0
    assert "intensity_meaning" in body


def test_config_api_client_passes_fixed_clock_timestamp(api_app):
    """Real request-building path: session.get with params from client clock."""
    test_client, _manager = api_app
    clock = FixedUtcClock(HISTORICAL)
    api = _make_client(test_client, carbon_aware=False, clock=clock)

    captured = {}
    real_get = api.session.get

    def capturing_get(url, params=None, **kwargs):
        captured["url"] = url
        captured["params"] = params
        return real_get(url, params=params, **kwargs)

    api.session.get = capturing_get
    cfg = api.get_client_config(0)

    assert captured["params"] == {"timestamp": HISTORICAL}
    assert "/client/0/config" in captured["url"]
    assert cfg.carbon_intensity == 100.0
    assert cfg.last_hour_update.startswith("2024-01-27T10:00:00")
    assert api.experiment_timestamp() == HISTORICAL


def test_rank_and_emissions_share_experiment_timestamp(api_app):
    test_client, _manager = api_app
    clock = FixedUtcClock(HISTORICAL)
    api = _make_client(test_client, carbon_aware=True, clock=clock)
    assert isinstance(api.rank_manager, CarbonAwareRankManager)

    carbon = api.get_carbon_intensity(0)
    all_ci = api.rank_manager.get_current_carbon_data()
    cfg = api.get_client_config(1)

    assert carbon == 100.0
    assert 0 in all_ci
    assert cfg.last_hour_update.startswith("2024-01-27T10:00:00")
    assert cfg.carbon_intensity == 300.0  # CN fixture at that hour
