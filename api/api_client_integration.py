import requests
import json
import numpy as np
import time
from typing import Dict, Optional, Any, List, Tuple
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import os


# Global LoRA rank configurations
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
    last_hour_update: Optional[int] = None

@dataclass
class CarbonAwareState:
    """State tracking for carbon-aware rank adaptation."""
    last_checked_hour: Optional[int] = None
    current_rank_assignments: Dict[int, str] = None
    last_carbon_intensities: Dict[int, float] = None


class HourChangeTracker:
    """Tracks hour boundaries for carbon monitoring."""

    def __init__(self):
        self.last_hour = None
    
    def get_current_timestamp(self) -> str:
        """Get current timestamp formatted for API calls."""
        current_time = datetime.now()
        hour_rounded = current_time.replace(minute=0, second=0, microsecond=0)
        return hour_rounded.strftime("%Y-%m-%dT%H:00:00")

    def check_hour_change(self) -> bool:
        """Check if the current hour has changed."""
        current_hour = datetime.now(timezone.utc).hour

        if self.last_hour is None:
            self.last_hour = current_hour
            return True
        
        if current_hour != self.last_hour:
            print(f"Handler: Hour changed from {self.last_hour} to {current_hour}")
            self.last_hour = current_hour
            return True
        
        return False


class CarbonAwareRankManager:
    """Manages carbon-aware rank adaptation based on API data."""

    def __init__(self, api_client: 'ConfigAPIClient'):
        self.api_client = api_client
        self.hour_tracker = HourChangeTracker()
        self.state = CarbonAwareState()

        self._initialize_real_time_ranks()
    
    def _initialize_real_time_ranks(self):
        """Calculate initial rank assignments based on current carbon intensity."""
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
        """Determine if ranks should be checked based on hour change."""
        return self.hour_tracker.check_hour_change()
    
    def calculate_quartiles_and_assign_ranks(self, carbon_intensities: Dict[int, float]) -> Dict[int, str]:
        """Calculate quartiles and assign ranks based on carbon intensity data."""
        if not carbon_intensities:
            raise ValueError("No carbon intensity data available")
        
        values = list(carbon_intensities.values())
        num_clients = len(values)

        if num_clients == 2:
            avg_carbon = np.mean(values)
            print(f"Handler: Carbon intensity average for 2 clients: {avg_carbon:.2f}")

            new_assignments = {}
            for client_id, carbon_intensity in carbon_intensities.items():
                if carbon_intensity <= avg_carbon:
                    rank_type = 'Type_1'
                else:
                    rank_type = 'Type_0'
                
                new_assignments[client_id] = rank_type
                print(f"Handler: Client {client_id}: carbon={carbon_intensity:.2f} -> {rank_type}")
        
        elif num_clients == 3:
            t1 = np.percentile(values, 33.33)
            t2 = np.percentile(values, 66.67)
            
            print(f"Handler: Carbon intensity tertiles: T1={t1:.2f}, T2={t2:.2f}")

            new_assignments = {}
            for client_id, carbon_intensity in carbon_intensities.items():
                if carbon_intensity <= t1:
                    rank_type = "Type_1"  # Lowest carbon - highest rank
                elif carbon_intensity <= t2:
                    rank_type = "Type_2"  # Medium carbon - medium rank
                else:
                    rank_type = "Type_0"  # Highest carbon - lowest rank
                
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
                    rank_type = "Type_1"  # Lowest carbon - highest rank (64)
                elif carbon_intensity <= q2:
                    rank_type = "Type_2"  # Low-medium carbon - mixed rank
                elif carbon_intensity <= q3:
                    rank_type = "Type_3"  # Medium-high carbon - low rank (16)
                else:
                    rank_type = "Type_0"  # Highest carbon - minimal rank (4)
                
                new_assignments[client_id] = rank_type
                print(f"Client {client_id}: carbon={carbon_intensity:.2f} -> {rank_type}")
        
        return new_assignments

    def get_current_carbon_data(self) -> Dict[int, float]:
        """Fetch current carbon intensity data for all clients."""
        try:
            timestamp = self.hour_tracker.get_current_timestamp()
            response = self.api_client.session.get(f"{self.api_client.api_base_url}/carbon/all/{timestamp}")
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
        """Get the rank configuration for a specific client."""
        rank_type = self.state.current_rank_assignments.get(client_id, "Type_0")
        return LORA_RANK_TYPES[rank_type].copy()
    
    def detect_rank_changes(self, new_assignments: Dict[int, str]) -> Dict[int, Tuple[str, str]]:
        """Detect which client need rank updates."""
        changes = {}
        for client_id, new_rank in new_assignments.items():
            old_rank = self.state.current_rank_assignments.get(client_id, "Type_0")
            if new_rank != old_rank:
                changes[client_id] = (old_rank, new_rank)
                print(f"Handler: Rank change detected for client {client_id}: {old_rank} -> {new_rank}")
        
        return changes

    def check_and_update_ranks(self) -> Tuple[bool, Dict[int, str], Dict[int, Tuple[str, str]]]:
        """Main method to check and update ranks based on carbon intensity."""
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

    def __init__(self, api_base_url: str = "http://localhost:8000", carbon_aware_enabled: bool = False):
        self.api_base_url = api_base_url.rstrip('/')
        self.session = requests.Session()
        self.carbon_aware_enabled = carbon_aware_enabled

        if not self.test_api_connection():
            raise RuntimeError("Handler: Failed to connect to the API. Please check the URL or server status.")
        
        self.num_clients = self._get_num_clients_from_api()
        print(f"Handler: ConfigAPIClient initialized with {self.num_clients} clients.")

        self.rank_manager = None
        if self.carbon_aware_enabled:
            self.rank_manager = CarbonAwareRankManager(self)
            print("Handler: Carbon-aware rank manager enabled.")
        else:
            print("Handler: Carbon-aware rank manager disabled.")
    
    def test_api_connection(self) -> bool:
        """Test connection to the API."""
        try:
            response = self.session.get(f"{self.api_base_url}/", timeout=5)
            response.raise_for_status()
            return True
        except requests.RequestException as e:
            print(f"Handler: API connection error: {e}")
            return False
    
    def _get_num_clients_from_api(self) -> int:
        """Fetch the number of clients from the API."""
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
    
    def get_client_config(self, client_id: int) -> ClientConfig:
        """Fetch configuration for a specific client."""
        try:
            response = self.session.get(f"{self.api_base_url}/client/{client_id}/config")
            response.raise_for_status()
            data = response.json()

            if self.carbon_aware_enabled:
                # Carbon-aware mode: get dynamic rank configuration
                return self._create_carbon_aware_config(client_id, data)
            else:
                # Traditional mode: simple configuration
                return self._create_traditional_config(client_id, data)
            
        except requests.RequestException as e:
            print(f"Handler: Error fetching client config for {client_id}: {e}")
            raise RuntimeError(f"Handler: API call failed for client {client_id} config: {e}")
        except (KeyError, ValueError) as e:
            print(f"Handler: Invalid config format for client {client_id}: {e}")
            raise RuntimeError(f"Handler: Invalid API response format for client {client_id}: {e}")
    
    def _create_carbon_aware_config(self, client_id: int, data: dict) -> ClientConfig:
        """Create configuration for carbon-aware mode."""
        if not self.rank_manager:
            raise RuntimeError(f"Handler: Rank manager required for carbon-aware mode")
        
        current_rank_type = self.rank_manager.state.current_rank_assignments.get(client_id, "Type_0")
        rank_config = self.rank_manager.get_rank_config_for_client(client_id)
        
        config = ClientConfig(
            client_id=client_id,
                carbon_intensity=data["carbon_config"]["carbon_intensity"],
                region=data["carbon_config"]["region"],
                dataset_path=data["dataset_config"]["training_path"],
                # TODO: Make measurement_enabled configurable
                measurement_enabled=data["carbon_config"].get("measurement_enabled", True),
                current_rank_type=current_rank_type,
                rank_config=rank_config,
                last_hour_update=datetime.now().hour
        )
        
        print(f"Handler: Carbon-aware config for client {client_id}: "
              f"region={config.region}, carbon_intensity={config.carbon_intensity}, "
              f"rank_type={config.current_rank_type}")
        return config
    
    def _create_traditional_config(self, client_id: int, data: dict) -> ClientConfig:
        """Create configuration for traditional mode."""
        config = ClientConfig(
            client_id=client_id,
            carbon_intensity=data["carbon_config"]["carbon_intensity"],
            region=data["carbon_config"]["region"],
            dataset_path=data["dataset_config"]["training_path"],
            measurement_enabled=data["carbon_config"].get("measurement_enabled", True),
            current_rank_type="Undefined",
            rank_config=None,
            last_hour_update=datetime.now().hour
        )
        
        print(f"Handler: Traditional config for client {client_id}: "
              f"region={config.region}, carbon_intensity={config.carbon_intensity}")
        return config
        
    def get_carbon_intensity(self, client_id: int) -> float:
        """Get the carbon intensity for a specific client."""
        try:
            timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00:00")
            response = self.session.get(f"{self.api_base_url}/client/{client_id}/carbon/{timestamp}")
            response.raise_for_status()
            return response.json()["carbon_intensity"]
        except requests.RequestException as e:
            print(f"Handler: Error fetching carbon intensity for client {client_id}: {e}")
            raise RuntimeError(f"Handler: API call failed for client {client_id} carbon intensity: {e}")
    
    def get_dataset_paths(self, client_id: int) -> Dict[str, str]:
        """Get dataset paths for a specific client."""
        try:
            response = self.session.get(f"{self.api_base_url}/client/{client_id}/dataset/paths")
            response.raise_for_status()
            data = response.json()
            return {
                "training_path": data["training_path"],
                "eval_path": data["eval_path"],
                "test_path": data["test_path"]
            }
        except requests.RequestException as e:
            print(f"Handler: Error fetching dataset paths for client {client_id}: {e}")
            raise RuntimeError(f"Handler: API call failed for client {client_id} dataset paths: {e}")
    
    def check_and_update_carbon_aware_ranks(self) -> Tuple[bool, Dict[int, str], Dict[int, Tuple[str, str]]]:
        """Check and update carbon-aware ranks."""
        return self.rank_manager.check_and_update_ranks()


class CarbonEmissionCalculator:
    """Calculates carbon emissions based on client configurations."""

    # TODO: Fixed energy profile for flower simulation
    ENERGY_PROFILE_WATTS = 100.0

    def __init__(self, client_id: int, api_client: ConfigAPIClient):
        self.client_id = client_id
        self.api_client = api_client
        self.config: Optional[ClientConfig] = None
        self.start_time: Optional[float] = None

        self._initialize_config()
    
    def _initialize_config(self):
        """Initialize carbon tracking configuration from API."""
        self.config = self.api_client.get_client_config(self.client_id)
        if self.config is None:
            raise RuntimeError(f"Handler: Failed to retrieve configuration for client {self.client_id}")
    
    def start_tracking(self) -> bool:
        """Start carbon emission tracking."""
        if not self.config.measurement_enabled:
            print(f"Handler: Carbon measurement is disabled for client {self.client_id}.")
            return False
        
        try:
            self.start_time = time.time()

            print(f"Handler: Started carbon tracking for client {self.client_id} "
                  f"(region: {self.config.region})")
            return True
        
        except Exception as e:
            print(f"Handler: Error starting carbon tracking for client {self.client_id}: {e}")
            raise RuntimeError(f"Handler: Carbon tracking initialization failed: {e}")
        
    def stop_tracking(self) -> Optional[float]:
        """Stop carbon emission tracking and return total emissions."""
        if self.start_time is None:
            return None
        
        try:
            end_time = time.time()

            # Calculate total emissions
            total_emissions_kg = self._calculate_emissions_for_period(self.start_time, end_time)
            total_duration_hours = (end_time - self.start_time) / 3600.0
            total_energy_kwh = (self.ENERGY_PROFILE_WATTS * total_duration_hours) / 1000.0

            print(f"Handler: Carbon tracking stopped for client {self.client_id}. "
                  f"Total duration: {total_duration_hours:.4f}h, Energy: {total_energy_kwh:.6f} kWh, "
                  f"Total emissions: {total_emissions_kg:.6f} kg CO2")
            
            self.start_time = None  # Reset start time

            return total_emissions_kg
        except Exception as e:
            print(f"Handler: Error stopping carbon tracking for client {self.client_id}: {e}")
            raise RuntimeError(f"Handler: Carbon tracking termination failed: {e}")
    
    def _calculate_emissions_for_period(self, start_time: float, end_time: float) -> float:
        """Calculate carbon emissions for the given time period."""
        total_emissions_g = 0.0
        current_time = start_time

        while current_time < end_time:
            # Current hour boundary
            current_hour = datetime.fromtimestamp(current_time).replace(minute=0, second=0, microsecond=0)
            next_hour = current_hour + timedelta(hours=1)
            segment_end = min(end_time, next_hour.timestamp())

            # Calculate emissions for this hour segment
            duration_hours = (segment_end - current_time) / 3600.0
            energy_kwh = (self.ENERGY_PROFILE_WATTS * duration_hours) / 1000.0

            # Get carbon intensity for this hour
            hour_timestamp = current_hour.strftime("%Y-%m-%dT%H:00:00")
            carbon_intensity = self._get_carbon_intensity_for_hour(hour_timestamp)

            emissions_g = carbon_intensity * energy_kwh
            total_emissions_g += emissions_g

            print(f"Handler: Client {self.client_id} - Hour {current_hour.hour}: {duration_hours:.4f}h, "
                  f"carbon: {carbon_intensity:.2f} g CO2/kWh, "
                  f"emissions: {emissions_g:.6f} g CO2")
            
            current_time = segment_end
        
        return total_emissions_g / 1000.0  # Convert to kg
    
    def _get_carbon_intensity_for_hour(self, timestamp: str) -> float:
        """Fetch carbon intensity for the given hour from the API."""
        try:
            response = self.api_client.session.get(f"{self.api_client.api_base_url}/client/{self.client_id}/carbon/{timestamp}")
            response.raise_for_status()
            return response.json()["carbon_intensity"]
        except Exception as e:
            print(f"Handler: Error fetching carbon intensity for client {self.client_id} at {timestamp}: {e}")
            raise RuntimeError(f"Handler: API call failed for carbon intensity at {timestamp}: {e}")


# Server-side functions
def test_api_connection(api_base_url: str) -> bool:
    """Test API server connection (for server-side use)."""
    try:
        response = requests.get(f"{api_base_url}/", timeout=5)
        response.raise_for_status()
        return True
    except requests.RequestException as e:
        print(f"Handler: API connection test failed: {e}")
        return False

def configure_api_server(api_base_url: str, num_clients: int) -> bool:
    """Configure API server with number of clients (for server-side use)."""
    try:
        response = requests.post(f"{api_base_url}/config/active-clients/{num_clients}")
        response.raise_for_status()
        print(f"Handler: Successfully configured API for {num_clients} clients.")
        return True
    except requests.RequestException as e:
        print(f"Handler: Error configuring API server: {e}")
        return False

# Client-side functions
def create_client_summary(config: ClientConfig, emissions: Optional[float] = None) -> Dict[str, Any]:
    """Create a summary of client configuration and carbon emissions."""
    summary = {
        "client_id": config.client_id,
        "region": config.region,
        "carbon_intensity_g_co2_kwh": config.carbon_intensity,
        "current_rank_type": config.current_rank_type,
    }
    
    if emissions is not None:
        summary["emissions_kg_co2"] = emissions
        summary["emissions_g_co2"] = emissions * 1000
    
    return summary