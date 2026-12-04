# ============================================================================
# Global Configuration
# ============================================================================

DEFAULT_CONFIG_PATH = "./config"

CLIENT_REGIONS = {
    0: "AU-NSW",
    1: "CN",
    2: "US-CAL-LDWP",
    3: "NL",
}

CSV_FILENAMES = {
    0: "AU-NSW_2025_hourly.csv",
    1: "CN_2025_hourly.csv",
    2: "US-CAL-LDWP_2025_hourly.csv",
    3: "NL_2025_hourly.csv",
}

MAX_CLIENTS = 4

# ============================================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Optional, Any, Tuple
import uvicorn
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

from api.trace_validation import (
    INTENSITY_COL,
    UTC_COL,
    TraceValidationError,
    lookup_intensity_exact,
    validate_carbon_dataframe,
)
from flowertune_flexlora.time_clock import (
    UtcClock,
    WallUtcClock,
    floor_to_utc_hour,
    parse_utc_timestamp,
)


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
    """Manages client configurations with transactional activation."""

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        clock: Optional[UtcClock] = None,
    ):
        self.config_path = Path(config_path)
        self.clock: UtcClock = clock or WallUtcClock()
        self.client_data: Dict[int, pd.DataFrame] = {}
        self.client_regions = dict(CLIENT_REGIONS)
        self.csv_filenames = dict(CSV_FILENAMES)
        self.active_client_count: Optional[int] = None
        self.data_loaded = False
        print("API: ClientConfigManager initialized. Waiting for active client count...")

    def set_active_clients(
        self,
        num_clients: int,
        require_coverage: Optional[Tuple[datetime, datetime]] = None,
    ) -> None:
        """Atomically activate clients; failures leave previous state unchanged."""
        if num_clients < 1 or num_clients > MAX_CLIENTS:
            raise ValueError(
                f"API: Number of active clients must be between 1 and {MAX_CLIENTS}."
            )

        # Load into staging buffers only; commit on full success.
        staged_data: Dict[int, pd.DataFrame] = {}
        for client_id in range(num_clients):
            csv_path = self.config_path / str(client_id) / self.csv_filenames[client_id]
            if not csv_path.exists():
                raise FileNotFoundError(f"API: Carbon data file not found: {csv_path}.")
            try:
                raw = pd.read_csv(csv_path)
                staged_data[client_id] = validate_carbon_dataframe(
                    raw,
                    client_id=client_id,
                    require_coverage=require_coverage,
                )
            except TraceValidationError as exc:
                raise ValueError(f"API: Invalid carbon trace for client {client_id}: {exc}") from exc
            except Exception as exc:
                raise RuntimeError(
                    f"API: Error loading data for client {client_id}: {exc}"
                ) from exc

            self._validate_dataset_files_for_client(client_id)

        # Commit
        self.client_data = staged_data
        self.active_client_count = num_clients
        self.data_loaded = True
        print(
            f"API: Active client count set to {self.active_client_count}; "
            f"CSV/dataset validation committed."
        )

    def _validate_dataset_files_for_client(self, client_id: int) -> None:
        client_dir = self.config_path / str(client_id)
        required_files = [
            f"local_training_{client_id}.json",
            f"local_eval_{client_id}.json",
            f"local_test_{client_id}.json",
        ]
        for filename in required_files:
            file_path = client_dir / filename
            if not file_path.exists():
                raise FileNotFoundError(f"Dataset file not found: {file_path}")
        print(f"API: Validated dataset files for client {client_id}")

    def get_carbon_intensity(self, client_id: int, timestamp: str) -> float:
        if self.active_client_count is None or client_id not in self.client_data:
            raise ValueError(f"API: Client ID {client_id} not found / not activated.")
        try:
            target_time = parse_utc_timestamp(timestamp)
        except ValueError as exc:
            raise ValueError(
                f"API: Invalid timestamp format: {timestamp}. Use ISO UTC."
            ) from exc

        df = self.client_data[client_id]
        try:
            return lookup_intensity_exact(df, target_time)
        except TraceValidationError as exc:
            min_time = df[UTC_COL].min()
            max_time = df[UTC_COL].max()
            raise ValueError(
                f"API: {exc}. Data range ({min_time} to {max_time})"
            ) from exc

    def get_all_carbon_intensities(self, timestamp: str) -> Dict[int, float]:
        if self.active_client_count is None:
            raise ValueError("API: Active client count not set.")
        result = {}
        for client_id in range(self.active_client_count):
            result[client_id] = self.get_carbon_intensity(client_id, timestamp)
        return result

    def get_region(self, client_id: int) -> str:
        if client_id not in self.client_regions:
            raise ValueError(f"API: Client ID {client_id} not found.")
        if self.active_client_count is None or client_id >= self.active_client_count:
            raise ValueError(f"API: Client ID {client_id} is not active.")
        return self.client_regions[client_id]

    def get_dataset_paths(self, client_id: int) -> DatasetPaths:
        if self.active_client_count is None or client_id not in self.client_data:
            raise ValueError(f"API: Client ID {client_id} not found / not activated.")
        client_dir = self.config_path / str(client_id)
        return DatasetPaths(
            client_id=client_id,
            training_path=str(client_dir / f"local_training_{client_id}.json"),
            eval_path=str(client_dir / f"local_eval_{client_id}.json"),
            test_path=str(client_dir / f"local_test_{client_id}.json"),
        )

    def get_training_path(self, client_id: int) -> str:
        return self.get_dataset_paths(client_id).training_path

    def get_eval_path(self, client_id: int) -> str:
        return self.get_dataset_paths(client_id).eval_path

    def get_test_path(self, client_id: int) -> str:
        return self.get_dataset_paths(client_id).test_path


def create_app(
    config_path: str = DEFAULT_CONFIG_PATH,
    clock: Optional[UtcClock] = None,
) -> Tuple[FastAPI, ClientConfigManager]:
    """Factory for isolated API tests without real experiment artifacts."""
    app = FastAPI(title="FlexLoRA Client Configuration API", version="2.1.0")
    manager = ClientConfigManager(config_path=config_path, clock=clock)

    @app.get("/")
    async def root():
        return {
            "message": "FlexLoRA Client Configuration API v2.1",
            "description": "Carbon-aware federated learning configuration",
            "features": [
                "UTC carbon intensity lookups",
                "Transactional client activation",
                "Dynamic dataset paths",
            ],
            "active_clients": manager.active_client_count,
            "endpoints": {
                "carbon": {
                    "single_client": "/client/{client_id}/carbon/{timestamp}",
                    "all_clients": "/carbon/all/{timestamp}",
                },
                "datasets": {
                    "all_paths": "/client/{client_id}/dataset/paths",
                    "training": "/client/{client_id}/dataset/training",
                    "eval": "/client/{client_id}/dataset/eval",
                    "test": "/client/{client_id}/dataset/test",
                },
                "config": {
                    "set_active_clients": "/config/active-clients/{num_clients}",
                    "get_active_clients": "/config/active-clients",
                },
                "legacy": "/client/{client_id}/config",
            },
        }

    @app.post("/config/active-clients/{num_clients}")
    async def set_active_clients(num_clients: int):
        try:
            manager.set_active_clients(num_clients)
            return {"message": f"Active client count set to {num_clients}"}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    @app.get("/config/active-clients")
    async def get_active_clients():
        if manager.active_client_count is None:
            raise HTTPException(status_code=400, detail="Active client count not set.")
        return {"active_clients": manager.active_client_count}

    @app.get("/client/{client_id}/carbon/{timestamp}", response_model=CarbonIntensityResponse)
    async def get_client_carbon_intensity(client_id: int, timestamp: str):
        try:
            carbon_intensity = manager.get_carbon_intensity(client_id, timestamp)
            region = manager.get_region(client_id)
            return CarbonIntensityResponse(
                client_id=client_id,
                timestamp=timestamp,
                carbon_intensity=carbon_intensity,
                region=region,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    @app.get("/carbon/all/{timestamp}", response_model=AllClientsCarbon)
    async def get_all_clients_carbon(timestamp: str):
        try:
            carbon_data = manager.get_all_carbon_intensities(timestamp)
            clients_data = {}
            for client_id, carbon_intensity in carbon_data.items():
                clients_data[client_id] = {
                    "carbon_intensity": carbon_intensity,
                    "region": manager.get_region(client_id),
                }
            return AllClientsCarbon(timestamp=timestamp, clients=clients_data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    @app.get("/client/{client_id}/dataset/paths", response_model=DatasetPaths)
    async def get_client_dataset_paths(client_id: int):
        try:
            return manager.get_dataset_paths(client_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    @app.get("/client/{client_id}/dataset/training")
    async def get_client_training_path(client_id: int):
        try:
            path = manager.get_training_path(client_id)
            return {"client_id": client_id, "training_path": path}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    @app.get("/client/{client_id}/dataset/eval")
    async def get_client_eval_path(client_id: int):
        try:
            path = manager.get_eval_path(client_id)
            return {"client_id": client_id, "eval_path": path}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/client/{client_id}/dataset/test")
    async def get_client_test_path(client_id: int):
        try:
            path = manager.get_test_path(client_id)
            return {"client_id": client_id, "test_path": path}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/client/{client_id}/config", response_model=ClientConfiguration)
    async def get_client_config(client_id: int, timestamp: Optional[str] = None):
        """Return client config at an explicit UTC experiment timestamp.

        When ``timestamp`` is omitted, the API manager clock is used (wall by
        default for live operation). Clients with a controlled/fixed clock must
        pass their experiment hour explicitly so config, ranks, and emissions
        share one carbon-trace timestamp.
        """
        try:
            current_time = timestamp or manager.clock.format_hour()
            # Normalise via parse to keep hour flooring consistent
            current_time = floor_to_utc_hour(parse_utc_timestamp(current_time)).strftime(
                "%Y-%m-%dT%H:00:00+00:00"
            )
            carbon_intensity = manager.get_carbon_intensity(client_id, current_time)
            region = manager.get_region(client_id)
            dataset_paths = manager.get_dataset_paths(client_id)
            return ClientConfiguration(
                client_id=client_id,
                carbon_config={
                    "region": region,
                    "carbon_intensity": carbon_intensity,
                    "timestamp": current_time,
                    "intensity_meaning": (
                        "grid_carbon_intensity_g_per_kWh_at_experiment_timestamp"
                    ),
                },
                dataset_config={
                    "training_path": dataset_paths.training_path,
                    "eval_path": dataset_paths.eval_path,
                    "test_path": dataset_paths.test_path,
                },
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    return app, manager


app, config_manager = create_app()


if __name__ == "__main__":
    print("Starting FlexLoRA Configuration API Server v2.1...")
    print("API Documentation available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
