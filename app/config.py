"""Настройки на приложението.

Всичко се чете от environment variables (12-factor app принцип):
един и същ код върви локално, в Docker и в облака — сменяме само env-а.
"""
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_path: Path
    classes_path: Path
    top_k: int
    max_upload_mb: float
    log_level: str

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def get_settings() -> Settings:
    return Settings(
        model_path=Path(os.getenv("MODEL_PATH", "models/plant_disease_model.keras")),
        classes_path=Path(os.getenv("CLASSES_PATH", "models/class_names.json")),
        top_k=int(os.getenv("TOP_K", "3")),
        max_upload_mb=float(os.getenv("MAX_UPLOAD_MB", "5")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
