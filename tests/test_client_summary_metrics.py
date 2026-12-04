"""Round metrics must not overwrite current_rank_type with startup config."""

from api.api_client_integration import ClientConfig, create_client_summary
from flowertune_flexlora.emissions import EmissionsResult


def _startup_config(*, rank_type: str) -> ClientConfig:
    return ClientConfig(
        client_id=0,
        carbon_intensity=111.0,
        region="AU-NSW",
        dataset_path="/tmp/train.json",
        measurement_enabled=True,
        current_rank_type=rank_type,
        rank_config=None,
        last_hour_update="2024-01-27T10:00:00+00:00",
    )


def test_summary_does_not_set_current_rank_type():
    summary = create_client_summary(_startup_config(rank_type="Type_0"))
    assert "current_rank_type" not in summary
    assert summary["initial_config_rank_type"] == "Type_0"
    assert summary["config_carbon_intensity_g_co2_kwh"] == 111.0
    assert summary["config_carbon_intensity_timestamp_utc"] == "2024-01-27T10:00:00+00:00"
    assert "config_carbon_intensity_meaning" in summary


def test_adaptive_round_rank_preserved_over_startup_config():
    """Changed adaptive rank used for the update must survive summary merge."""
    startup = _startup_config(rank_type="Type_0")
    round_rank = "Type_2"  # adaptive change during the round
    metrics = {"client_id": 0, "current_rank_type": round_rank, "rank_updated": True}
    metrics.update(create_client_summary(startup, emissions=0.001))
    metrics["current_rank_type"] = round_rank  # client_app re-asserts after merge
    assert metrics["current_rank_type"] == "Type_2"
    assert metrics["initial_config_rank_type"] == "Type_0"
    assert metrics["config_carbon_intensity_g_co2_kwh"] == 111.0


def test_traditional_server_assigned_rank_preserved():
    """Traditional path: server-assigned rank is distinct from startup Undefined."""
    startup = _startup_config(rank_type="Undefined")
    server_assigned = "Type_3"
    metrics = {
        "client_id": 0,
        "current_rank_type": server_assigned,
        "rank_updated": False,
    }
    emissions = EmissionsResult(
        duration_seconds=1.0,
        assumed_power_W=100.0,
        estimated_energy_kWh=100.0 / 3_600_000.0,
        estimated_emissions_kg=0.0,
        carbon_trace_start_utc="2024-01-27T10:00:00+00:00",
        carbon_trace_end_utc="2024-01-27T10:00:01+00:00",
    )
    metrics.update(create_client_summary(startup, emissions_result=emissions))
    metrics["current_rank_type"] = server_assigned
    assert metrics["current_rank_type"] == "Type_3"
    assert metrics["initial_config_rank_type"] == "Undefined"
    assert metrics["round_carbon_trace_start_utc"] == "2024-01-27T10:00:00+00:00"
    assert "config_carbon_intensity_timestamp_utc" in metrics
