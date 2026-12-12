from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VISTA_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://vista:vista@localhost:5432/vista"
    storage_dir: Path = Path("/data")
    mock_enabled: bool = False
    mock_scenario: str = "sustained"
    max_upload_mb: int = 200
    cors_origins: str = "http://localhost:5173,http://localhost:8080"
    clip_seconds: float = 2.0
    stride_seconds: float = 1.0
    sample_fps: float = 2.0
    threshold: float = 0.7
    min_incident_seconds: float = 1.0
    merge_gap_seconds: float = 1.0
    lease_seconds: int = 90
    model_registry: Path = Path("/models/registry.json")
    model_root: Path = Path("/models")
    inference_device: str = "cpu"


settings = Settings()
