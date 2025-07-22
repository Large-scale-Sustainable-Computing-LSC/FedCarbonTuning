# ============================================================================
# Global Configuration
# ============================================================================

# Default configuration path
DEFAULT_CONFIG_PATH = "./config"

# Client region mappings
CLIENT_REGIONS = {
    0: "AU-NSW",
    1: "CN",
    2: "US-CAL-LDWP", 
    3: "NL"
}

# CSV filename mappings
CSV_FILENAMES = {
    0: "AU-NSW_2025_hourly.csv",
    1: "CN_2025_hourly.csv",
    2: "US-CAL-LDWP_2025_hourly.csv",
    3: "NL_2025_hourly.csv"
}

# Maximum number of clients (derived from configuration)
MAX_CLIENTS = 4

# ============================================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Optional, List, Any
import uvicorn
import pandas as pd
import os
from datetime import datetime, timezone
from pathlib import Path

# Models
class CarbonIntensityResponse(BaseModel):
    client_id: int
    timestamp: str
    carbon_intensity: float
    region: str

class AllClientsCarbon(BaseModel):
    timestamp: str
    clients: Dict[int, Dict[str, Any]]

class DatasetPaths(BaseModel):
    client_id: int
    training_path: str
    eval_path: str
    test_path: str

class ClientConfiguration(BaseModel):
    client_id: int
    carbon_config: Dict[str, Any]
    dataset_config: Dict[str, Any]

class ClientConfigManager:
    """Manages client configurations."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config_path = Path(config_path)
        self.client_data = {}
        self.client_regions = CLIENT_REGIONS
        self.csv_filenames = CSV_FILENAMES
        self.active_client_count = None
        self.data_loaded = False

        print(f"API: ClientConfigManager initialized. Waiting for active client count...")

    def set_active_clients(self, num_clients: int):
        """Set the number of active clients."""
        if num_clients < 1 or num_clients > MAX_CLIENTS:
            raise ValueError(f"API: Number of active clients must be between 1 and {MAX_CLIENTS}.")

        self.active_client_count = num_clients
        print(f"API: Active client count set to {self.active_client_count}.")

        if not self.data_loaded:
            self._load_csv_data()
            self._validate_dataset_files()
            print(f"API: CSV data loaded and dataset files validated for {self.active_client_count} clients.")
    
    def _load_csv_data(self):
        """Load carbon intensity data from CSV files."""
        if self.active_client_count is None:
            raise ValueError("API: Active client count must be set before loading data.")

        for client_id in range(self.active_client_count):
            csv_path = self.config_path / str(client_id) / self.csv_filenames[client_id]
            
            if not csv_path.exists():
                raise FileNotFoundError(f"API: Carbon data file not found: {csv_path}.")

            try:
                df = pd.read_csv(csv_path)

                if 'Datetime (UTC)' not in df.columns:
                    raise ValueError(f"API: Missing 'Datetime (UTC)' column in {csv_path}")
                if 'Carbon intensity gCO₂eq/kWh (direct)' not in df.columns:
                    raise ValueError(f"API: Missing 'Carbon intensity gCO₂eq/kWh (direct)' column in {csv_path}")
                
                df['Datetime (UTC)'] = pd.to_datetime(df['Datetime (UTC)'], utc=True)
                self.client_data[client_id] = df
                print(f"API: Successfully loaded carbon data for client {client_id}")
            except Exception as e:
                raise RuntimeError(f"API: Error loading data for client {client_id}: {e}")

        self.data_loaded = True
    
    def _validate_dataset_files(self):
        """Validate the existence of dataset files for each client."""
        if self.active_client_count is None:
            raise ValueError("API: Active client count must be set before validating dataset files.")

        for client_id in range(self.active_client_count):
            client_dir = self.config_path / str(client_id)
            required_files = [
                f"local_training_{client_id}.json",
                f"local_eval_{client_id}.json", 
                f"local_test_{client_id}.json"
            ]

            for filename in required_files:
                file_path = client_dir / filename
                if not file_path.exists():
                    raise FileNotFoundError(f"Dataset file not found: {file_path}")
            
            print(f"API: Validated dataset files for client {client_id}")
    
    # Carbon-related methods
    def get_carbon_intensity(self, client_id: int, timestamp: str) -> float:
        """Get carbon intensity for a specific client at a given timestamp."""
        if client_id not in self.client_data:
            raise ValueError(f"API: Client ID {client_id} not found.")

        try:
            target_time = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            if target_time.tzinfo is None:
                target_time = target_time.replace(tzinfo=timezone.utc)
        except ValueError:
            raise ValueError(f"API: Invalid timestamp format: {timestamp}. Use ISO format like '2025-01-01T01:00:00'")
        
        df = self.client_data[client_id]

        target_hour = target_time.replace(minute=0, second=0, microsecond=0)

        # Check if timestamp is within data range
        min_time = df['Datetime (UTC)'].min()
        max_time = df['Datetime (UTC)'].max()
        
        if target_hour < min_time or target_hour > max_time:
            raise ValueError(f"API: Timestamp {timestamp} is outside data range ({min_time} to {max_time})")
        
        matching_row = df[df['Datetime (UTC)'] == target_hour]

        if matching_row.empty:
            raise ValueError(f"API: No data found for client {client_id} at {target_hour}")
        
        carbon_intensity = matching_row.iloc[0]['Carbon intensity gCO₂eq/kWh (direct)']

        return float(carbon_intensity)
    
    def get_all_carbon_intensities(self, timestamp: str) -> Dict[int, float]:
        """Get carbon intensity for all clients at a given timestamp."""
        
        result = {}
        for client_id in range(self.active_client_count):
            try:
                result[client_id] = self.get_carbon_intensity(client_id, timestamp)
            except Exception as e:
                print(f"API: Error getting carbon intensity for client {client_id} at {timestamp}: {e}")
                raise
        return result
    
    def get_region(self, client_id: int) -> str:
        """Get the region for a specific client."""
        if client_id not in self.client_regions:
            raise ValueError(f"API: Client ID {client_id} not found.")
        return self.client_regions[client_id]
    
    # Dataset-related methods
    def get_dataset_paths(self, client_id: int) -> DatasetPaths:
        """Get dataset paths for a specific client."""
        if client_id not in self.client_data:
            raise ValueError(f"API: Client ID {client_id} not found.")
        
        client_dir = self.config_path / str(client_id)

        return DatasetPaths(
            client_id=client_id,
            training_path=str(client_dir / f"local_training_{client_id}.json"),
            eval_path=str(client_dir / f"local_eval_{client_id}.json"),
            test_path=str(client_dir / f"local_test_{client_id}.json")
        )
    
    def get_training_path(self, client_id: int) -> str:
        """Get training dataset path for a client."""
        return self.get_dataset_paths(client_id).training_path
    
    def get_eval_path(self, client_id: int) -> str:
        """Get evaluation dataset path for a client."""
        return self.get_dataset_paths(client_id).eval_path
    
    def get_test_path(self, client_id: int) -> str:
        """Get test dataset path for a client."""
        return self.get_dataset_paths(client_id).test_path

app = FastAPI(title="FlexLoRA Client Configuration API", version="2.0.0")

try:
    config_manager = ClientConfigManager()
    print("API: ClientConfigManager initialized successfully.")
except Exception as e:
    print(f"API: Error initializing ClientConfigManager: {e}")
    raise

@app.get("/")
async def root():
    return {
        "message": "FlexLoRA Client Configuration API v2.0",
        "description": "Carbon-aware federated learning configuration",
        "features": ["Real-time carbon intensity", "Dynamic dataset paths", "Dynamic client count"],
        "endpoints": {
            "carbon": {
                "single_client": "/client/{client_id}/carbon/{timestamp}",
                "all_clients": "/carbon/all/{timestamp}"
            },
            "datasets": {
                "all_paths": "/client/{client_id}/dataset/paths",
                "training": "/client/{client_id}/dataset/training",
                "eval": "/client/{client_id}/dataset/eval", 
                "test": "/client/{client_id}/dataset/test"
            },
            "config": {
                "set_active_clients": "/config/active-clients/{num_clients}",
                "get_active_clients": "/config/active-clients"
            },
            "legacy": "/client/{client_id}/config"
        }
    }

@app.post("/config/active-clients/{num_clients}")
async def set_active_clients(num_clients: int):
    """Set the number of active clients."""
    try:
        config_manager.set_active_clients(num_clients)
        return {"message": f"Active client count set to {num_clients}"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

@app.get("/config/active-clients")
async def get_active_clients():
    """Get the current number of active clients."""
    if config_manager.active_client_count is None:
        raise HTTPException(status_code=400, detail="Active client count not set.")
    return {"active_clients": config_manager.active_client_count}

# Carbon intensity endpoints
@app.get("/client/{client_id}/carbon/{timestamp}", response_model=CarbonIntensityResponse)
async def get_client_carbon_intensity(client_id: int, timestamp: str):
    """Get carbon intensity for a specific client at a given timestamp."""
    try:
        carbon_intensity = config_manager.get_carbon_intensity(client_id, timestamp)
        region = config_manager.get_region(client_id)

        return CarbonIntensityResponse(
            client_id=client_id,
            timestamp=timestamp,
            carbon_intensity=carbon_intensity,
            region=region
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

@app.get("/carbon/all/{timestamp}", response_model=AllClientsCarbon)
async def get_all_clients_carbon(timestamp: str):
    """Get carbon intensity for all clients at a given timestamp."""
    try:
        carbon_data = config_manager.get_all_carbon_intensities(timestamp)

        clients_data = {}
        for client_id, carbon_intensity in carbon_data.items():
            clients_data[client_id] = {
                "carbon_intensity": carbon_intensity,
                "region": config_manager.get_region(client_id)
            }

        return AllClientsCarbon(
            timestamp=timestamp,
            clients=clients_data
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

# Dataset path endpoints
@app.get("/client/{client_id}/dataset/paths", response_model=DatasetPaths)
async def get_client_dataset_paths(client_id: int):
    """Get all dataset paths for a specific client."""
    try:
        return config_manager.get_dataset_paths(client_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

@app.get("/client/{client_id}/dataset/training")
async def get_client_training_path(client_id: int):
    """Get training dataset path for a specific client."""
    try:
        path = config_manager.get_training_path(client_id)
        return {"client_id": client_id, "training_path": path}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

@app.get("/client/{client_id}/dataset/eval")
async def get_client_eval_path(client_id: int):
    """Get evaluation dataset path for a specific client."""
    try:
        path = config_manager.get_eval_path(client_id)
        return {"client_id": client_id, "eval_path": path}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/client/{client_id}/dataset/test")
async def get_client_test_path(client_id: int):
    """Get test dataset path for a specific client."""
    try:
        path = config_manager.get_test_path(client_id)
        return {"client_id": client_id, "test_path": path}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/client/{client_id}/config", response_model=ClientConfiguration)
async def get_client_config(client_id: int):
    """Get configuration for a specific client."""
    try:
        current_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00:00")
        
        # Get carbon config
        carbon_intensity = config_manager.get_carbon_intensity(client_id, current_time)
        region = config_manager.get_region(client_id)
        
        # Get dataset config
        dataset_paths = config_manager.get_dataset_paths(client_id)
        
        return ClientConfiguration(
            client_id=client_id,
            carbon_config={
                "region": region,
                "carbon_intensity": carbon_intensity,
                "timestamp": current_time
            },
            dataset_config={
                "training_path": dataset_paths.training_path,
                "eval_path": dataset_paths.eval_path,
                "test_path": dataset_paths.test_path
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

if __name__ == "__main__":
    print("Starting FlexLoRA Configuration API Server v2.0...")
    print("Features: Real-time carbon intensity + Dynamic dataset paths + Dynamic client count")
    print("API Documentation available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)