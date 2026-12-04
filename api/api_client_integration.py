import requests
from typing import Dict, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime

from flowertune_flexlora.time_clock import (
    HourBoundaryTracker,
    UtcClock,
    WallUtcClock,
)
from flowertune_flexlora.emissions import (
    EmissionsResult,
    FixedPowerEmissionTracker,
)


# Global LoRA rank configurations (relative / original types unchanged)
LORA_RANK_TYPES = {
    'Type_0': {'q_proj': 8, 'v_proj': 8, 'k_proj': 8, 'o_proj': 8,
                'gate_proj': 8, 'down_proj': 8, 'up_proj': 8},
    'Type_1': {'q_proj': 128, 'v_proj': 128, 'k_proj': 128, 'o_proj': 128,
                'gate_proj': 128, 'down_proj': 128, 'up_proj': 128},
    'Type_2': {'q_proj': 32, 'v_proj': 32, 'k_proj': 32, 'o_proj': 32,
                'gate_proj': 128, 'down_proj': 128, 'up_proj': 128},
    'Type_3': {'q_proj': 32, 'v_proj': 32, 'k_proj': 32, 'o_proj': 32,
                'gate_proj': 32, 'down_proj': 32, 'up_proj': 32}
}


@dataclass
class ClientConfig:
    """Client configuration from API."""
    client_id: int
    carbon_intensity: float
    region: str
    dataset_path: str
    measurement_enabled: bool
    current_rank_type: str = "Type_0"
    rank_config: Optional[Dict[str, int]] = None
    last_hour_update: Optional[str] = None


@dataclass
class CarbonAwareState:
    """State tracking for carbon-aware rank adaptation."""
    last_checked_hour: Optional[str] = None
    current_rank_assignments: Dict[int, str] = None
    last_carbon_intensities: Dict[int, float] = None


class CarbonAwareRankManager:
    """Manages carbon-aware rank adaptation based on API data (relative quantiles)."""

    def __init__(self, api_client: 'ConfigAPIClient'):
        self.api_client = api_client
        self.hour_tracker = HourBoundaryTracker(api_client.clock)
        self.state = CarbonAwareState()
        self._initialize_real_time_ranks()

    def _initialize_real_time_ranks(self):
        try:
            carbon_data = self.get_current_carbon_data()
            initial_assignments = self.calculate_quartiles_and_assign_ranks(carbon_data)
            self.state.current_rank_assignments = initial_assignments
            self.state.last_carbon_intensities = carbon_data
            print(f"Handler: Initialized with real-time ranks: {initial_assignments}")
        except Exception as e:
            print(f"Handler: Error initializing real-time ranks: {e}")
            raise RuntimeError(f"Handler: Failed to initialize real-time ranks: {e}")

    def should_check_ranks(self) -> bool:
        return self.hour_tracker.check_hour_change()

    def calculate_quartiles_and_assign_ranks(self, carbon_intensities: Dict[int, float]) -> Dict[int, str]:
        """Original relative-quantile / tertile / average rank assignment."""
        import numpy as np

        if not carbon_intensities:
            raise ValueError("No carbon intensity data available")

        values = list(carbon_intensities.values())
        num_clients = len(values)

        if num_clients == 2:
            avg_carbon = np.mean(values)
            print(f"Handler: Carbon intensity average for 2 clients: {avg_carbon:.2f}")
            new_assignments = {}
            for client_id, carbon_intensity in carbon_intensities.items():
                rank_type = 'Type_1' if carbon_intensity <= avg_carbon else 'Type_0'
                new_assignments[client_id] = rank_type
                print(f"Handler: Client {client_id}: carbon={carbon_intensity:.2f} -> {rank_type}")

        elif num_clients == 3:
            t1 = np.percentile(values, 33.33)
            t2 = np.percentile(values, 66.67)
            print(f"Handler: Carbon intensity tertiles: T1={t1:.2f}, T2={t2:.2f}")
            new_assignments = {}
            for client_id, carbon_intensity in carbon_intensities.items():
                if carbon_intensity <= t1:
                    rank_type = "Type_1"
                elif carbon_intensity <= t2:
                    rank_type = "Type_2"
                else:
                    rank_type = "Type_0"
                new_assignments[client_id] = rank_type
                print(f"Handler: Client {client_id}: carbon={carbon_intensity:.2f} -> {rank_type}")

        else:
            q1 = np.percentile(values, 25)
            q2 = np.percentile(values, 50)
            q3 = np.percentile(values, 75)
            print(f"Handler: Carbon intensity quartiles: Q1={q1:.2f}, Q2={q2:.2f}, Q3={q3:.2f}")
            new_assignments = {}
            for client_id, carbon_intensity in carbon_intensities.items():
                if carbon_intensity <= q1:
                    rank_type = "Type_1"
                elif carbon_intensity <= q2:
                    rank_type = "Type_2"
                elif carbon_intensity <= q3:
                    rank_type = "Type_3"
                else:
                    rank_type = "Type_0"
                new_assignments[client_id] = rank_type
                print(f"Client {client_id}: carbon={carbon_intensity:.2f} -> {rank_type}")

        return new_assignments

    def get_current_carbon_data(self) -> Dict[int, float]:
        try:
            timestamp = self.api_client.experiment_timestamp()
            response = self.api_client.session.get(
                f"{self.api_client.api_base_url}/carbon/all/{timestamp}"
            )
            response.raise_for_status()
            data = response.json()
            carbon_intensities = {}
            for client_id, client_data in data["clients"].items():
                carbon_intensities[int(client_id)] = client_data["carbon_intensity"]
            print(f"Handler: Retrieved carbon data for timestamp {timestamp}: {carbon_intensities}")
            return carbon_intensities
        except Exception as e:
            print(f"Handler: Error fetching current carbon data: {e}")
            raise RuntimeError(f"API call failed - carbon data unavailable: {e}")

    def get_rank_config_for_client(self, client_id: int) -> Dict[str, int]:
        rank_type = self.state.current_rank_assignments.get(client_id, "Type_0")
        return LORA_RANK_TYPES[rank_type].copy()

    def detect_rank_changes(self, new_assignments: Dict[int, str]) -> Dict[int, Tuple[str, str]]:
        changes = {}
        for client_id, new_rank in new_assignments.items():
            old_rank = self.state.current_rank_assignments.get(client_id, "Type_0")
            if new_rank != old_rank:
                changes[client_id] = (old_rank, new_rank)
                print(f"Handler: Rank change detected for client {client_id}: {old_rank} -> {new_rank}")
        return changes

    def check_and_update_ranks(self) -> Tuple[bool, Dict[int, str], Dict[int, Tuple[str, str]]]:
        if not self.should_check_ranks():
            return False, self.state.current_rank_assignments, {}
        carbon_data = self.get_current_carbon_data()
        new_assignments = self.calculate_quartiles_and_assign_ranks(carbon_data)
        rank_changes = self.detect_rank_changes(new_assignments)
        self.state.current_rank_assignments = new_assignments
        self.state.last_carbon_intensities = carbon_data
        should_update = len(rank_changes) > 0
        return should_update, new_assignments, rank_changes


class ConfigAPIClient:
    """Client for interacting with the configuration API."""

    def __init__(
        self,
        api_base_url: str = "http://localhost:8000",
        carbon_aware_enabled: bool = False,
        clock: Optional[UtcClock] = None,
    ):
        self.api_base_url = api_base_url.rstrip('/')
        self.session = requests.Session()
        self.carbon_aware_enabled = carbon_aware_enabled
        self.clock: UtcClock = clock or WallUtcClock()

        if not self.test_api_connection():
            raise RuntimeError(
                "Handler: Failed to connect to the API. Please check the URL or server status."
            )

        self.num_clients = self._get_num_clients_from_api()
        print(f"Handler: ConfigAPIClient initialized with {self.num_clients} clients.")

        self.rank_manager = None
        if self.carbon_aware_enabled:
            self.rank_manager = CarbonAwareRankManager(self)
            print("Handler: Carbon-aware rank manager enabled.")
        else:
            print("Handler: Carbon-aware rank manager disabled.")

    def test_api_connection(self) -> bool:
        try:
            response = self.session.get(f"{self.api_base_url}/", timeout=5)
            response.raise_for_status()
            return True
        except requests.RequestException as e:
            print(f"Handler: API connection error: {e}")
            return False

    def _get_num_clients_from_api(self) -> int:
        try:
            response = self.session.get(f"{self.api_base_url}/config/active-clients")
            response.raise_for_status()
            data = response.json()
            num_clients = data["active_clients"]
            print(f"Handler: Retrieved active client count from API: {num_clients}")
            return num_clients
        except requests.RequestException as e:
            print(f"Handler: Error fetching active client count: {e}")
            raise RuntimeError(f"Handler: Cannot determine number of clients from API: {e}")

    def experiment_timestamp(self, at: Optional[datetime] = None) -> str:
        """UTC hour string used for config, rank, and emissions lookups."""
        if at is None:
            return self.clock.format_hour()
        return self.clock.format_hour(at)

    def get_client_config(
        self,
        client_id: int,
        timestamp: Optional[str] = None,
    ) -> ClientConfig:
        """Fetch config at an explicit experiment timestamp (client clock).

        Passes ``timestamp`` to the API so the server does not independently
        sample its own wall clock when the client uses a fixed/historical clock.
        Omitting ``timestamp`` defaults to this client's clock hour (wall in
        normal live operation).
        """
        try:
            ts = timestamp or self.experiment_timestamp()
            response = self.session.get(
                f"{self.api_base_url}/client/{client_id}/config",
                params={"timestamp": ts},
            )
            response.raise_for_status()
            data = response.json()
            if self.carbon_aware_enabled:
                return self._create_carbon_aware_config(client_id, data, ts)
            return self._create_traditional_config(client_id, data, ts)
        except requests.RequestException as e:
            print(f"Handler: Error fetching client config for {client_id}: {e}")
            raise RuntimeError(f"Handler: API call failed for client {client_id} config: {e}")
        except (KeyError, ValueError) as e:
            print(f"Handler: Invalid config format for client {client_id}: {e}")
            raise RuntimeError(f"Handler: Invalid API response format for client {client_id}: {e}")

    def _create_carbon_aware_config(
        self, client_id: int, data: dict, timestamp: str
    ) -> ClientConfig:
        if not self.rank_manager:
            raise RuntimeError("Handler: Rank manager required for carbon-aware mode")
        current_rank_type = self.rank_manager.state.current_rank_assignments.get(client_id, "Type_0")
        rank_config = self.rank_manager.get_rank_config_for_client(client_id)
        stamp = data["carbon_config"].get("timestamp", timestamp)
        config = ClientConfig(
            client_id=client_id,
            carbon_intensity=data["carbon_config"]["carbon_intensity"],
            region=data["carbon_config"]["region"],
            dataset_path=data["dataset_config"]["training_path"],
            measurement_enabled=data["carbon_config"].get("measurement_enabled", True),
            current_rank_type=current_rank_type,
            rank_config=rank_config,
            last_hour_update=stamp,
        )
        print(
            f"Handler: Carbon-aware config for client {client_id}: "
            f"region={config.region}, carbon_intensity={config.carbon_intensity}, "
            f"timestamp={stamp}, rank_type={config.current_rank_type}"
        )
        return config

    def _create_traditional_config(
        self, client_id: int, data: dict, timestamp: str
    ) -> ClientConfig:
        stamp = data["carbon_config"].get("timestamp", timestamp)
        config = ClientConfig(
            client_id=client_id,
            carbon_intensity=data["carbon_config"]["carbon_intensity"],
            region=data["carbon_config"]["region"],
            dataset_path=data["dataset_config"]["training_path"],
            measurement_enabled=data["carbon_config"].get("measurement_enabled", True),
            current_rank_type="Undefined",
            rank_config=None,
            last_hour_update=stamp,
        )
        print(
            f"Handler: Traditional config for client {client_id}: "
            f"region={config.region}, carbon_intensity={config.carbon_intensity}, "
            f"timestamp={stamp}"
        )
        return config

    def get_carbon_intensity(self, client_id: int, at: Optional[datetime] = None) -> float:
        try:
            timestamp = self.experiment_timestamp(at)
            response = self.session.get(
                f"{self.api_base_url}/client/{client_id}/carbon/{timestamp}"
            )
            response.raise_for_status()
            return response.json()["carbon_intensity"]
        except requests.RequestException as e:
            print(f"Handler: Error fetching carbon intensity for client {client_id}: {e}")
            raise RuntimeError(
                f"Handler: API call failed for client {client_id} carbon intensity: {e}"
            )

    def get_dataset_paths(self, client_id: int) -> Dict[str, str]:
        try:
            response = self.session.get(f"{self.api_base_url}/client/{client_id}/dataset/paths")
            response.raise_for_status()
            data = response.json()
            return {
                "training_path": data["training_path"],
                "eval_path": data["eval_path"],
                "test_path": data["test_path"],
            }
        except requests.RequestException as e:
            print(f"Handler: Error fetching dataset paths for client {client_id}: {e}")
            raise RuntimeError(f"Handler: API call failed for client {client_id} dataset paths: {e}")

    def check_and_update_carbon_aware_ranks(self) -> Tuple[bool, Dict[int, str], Dict[int, Tuple[str, str]]]:
        return self.rank_manager.check_and_update_ranks()


class CarbonEmissionCalculator:
    """Fixed-power emission tracker wrapper labelled ``fixed_power_estimate``."""

    DEFAULT_POWER_W = 100.0

    def __init__(
        self,
        client_id: int,
        api_client: ConfigAPIClient,
        assumed_power_w: float = DEFAULT_POWER_W,
    ):
        self.client_id = client_id
        self.api_client = api_client
        self.config: Optional[ClientConfig] = None
        self.assumed_power_w = float(assumed_power_w)
        self.accounting_mode = "fixed_power_estimate"
        self._tracker: Optional[FixedPowerEmissionTracker] = None
        self.last_result: Optional[EmissionsResult] = None
        self._initialize_config()

    def _initialize_config(self):
        self.config = self.api_client.get_client_config(self.client_id)
        if self.config is None:
            raise RuntimeError(
                f"Handler: Failed to retrieve configuration for client {self.client_id}"
            )

    def _intensity_lookup(self, hour_utc: datetime) -> float:
        timestamp = hour_utc.strftime("%Y-%m-%dT%H:00:00+00:00")
        response = self.api_client.session.get(
            f"{self.api_client.api_base_url}/client/{self.client_id}/carbon/{timestamp}"
        )
        response.raise_for_status()
        return float(response.json()["carbon_intensity"])

    def start_tracking(self) -> bool:
        if not self.config.measurement_enabled:
            print(f"Handler: Carbon measurement is disabled for client {self.client_id}.")
            return False
        self._tracker = FixedPowerEmissionTracker(
            clock=self.api_client.clock,
            intensity_lookup=self._intensity_lookup,
            assumed_power_w=self.assumed_power_w,
            enabled=True,
        )
        ok = self._tracker.start()
        print(
            f"Handler: Started fixed_power_estimate tracking for client {self.client_id} "
            f"(region: {self.config.region}, power_W={self.assumed_power_w})"
        )
        return ok

    def stop_tracking(self, *, success: bool = True) -> Optional[float]:
        """Stop tracking. Partial/failed rounds return None and clear state."""
        if self._tracker is None:
            return None
        try:
            result = self._tracker.stop(success=success)
            self.last_result = result
            if result is None:
                print(
                    f"Handler: Carbon tracking cleared for client {self.client_id} "
                    f"without completed-round record (success={success})."
                )
                return None
            print(
                f"Handler: Carbon tracking stopped for client {self.client_id}. "
                f"duration_seconds={result.duration_seconds:.4f}, "
                f"assumed_power_W={result.assumed_power_W}, "
                f"estimated_energy_kWh={result.estimated_energy_kWh:.6f}, "
                f"estimated_emissions_kg={result.estimated_emissions_kg:.6f}"
            )
            return result.estimated_emissions_kg
        except Exception:
            # Intensity lookup / validation failures must not leave a stale success.
            self.last_result = None
            raise
        finally:
            self._tracker = None

    def abort_tracking(self) -> None:
        """Clear tracker state after errors without recording success."""
        self.stop_tracking(success=False)


def test_api_connection(api_base_url: str) -> bool:
    try:
        response = requests.get(f"{api_base_url}/", timeout=5)
        response.raise_for_status()
        return True
    except requests.RequestException as e:
        print(f"Handler: API connection test failed: {e}")
        return False


def configure_api_server(api_base_url: str, num_clients: int) -> bool:
    try:
        response = requests.post(f"{api_base_url}/config/active-clients/{num_clients}")
        response.raise_for_status()
        print(f"Handler: Successfully configured API for {num_clients} clients.")
        return True
    except requests.RequestException as e:
        print(f"Handler: Error configuring API server: {e}")
        return False


def create_client_summary(
    config: ClientConfig,
    emissions: Optional[float] = None,
    emissions_result: Optional[EmissionsResult] = None,
) -> Dict[str, Any]:
    """Summarise *initial/config* metadata only.

    Does **not** set ``current_rank_type`` (round rank must be supplied by the
    caller for the update actually returned). Startup carbon intensity is labelled
    with its experiment timestamp and must not be read as round-current CI.
    """
    summary = {
        "client_id": config.client_id,
        "region": config.region,
        "initial_config_rank_type": config.current_rank_type,
        "config_carbon_intensity_g_co2_kwh": config.carbon_intensity,
        "config_carbon_intensity_timestamp_utc": config.last_hour_update,
        "config_carbon_intensity_meaning": (
            "grid_intensity_at_config_fetch_experiment_timestamp_not_necessarily_round_training_CI"
        ),
        "accounting_mode": "fixed_power_estimate",
    }
    if emissions_result is not None:
        summary.update(emissions_result.as_metrics())
        summary["accounting_boundary"] = emissions_result.accounting_boundary
        summary["round_carbon_trace_start_utc"] = emissions_result.carbon_trace_start_utc
        summary["round_carbon_trace_end_utc"] = emissions_result.carbon_trace_end_utc
    elif emissions is not None:
        summary["emissions_kg_co2"] = emissions
        summary["emissions_g_co2"] = emissions * 1000
        summary["estimated_emissions_kg"] = emissions
    return summary
