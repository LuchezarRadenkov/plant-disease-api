"""Pydantic схеми = "договорът" на API-то.

FastAPI ги ползва, за да:
  1) валидира/сериализира отговорите,
  2) генерира автоматично документацията в /docs (OpenAPI).
"""
from pydantic import BaseModel, Field


class Prediction(BaseModel):
    class_name: str = Field(..., examples=["Tomato___Early_blight"], description="Суровото име на класа")
    label: str = Field(..., examples=["Tomato: Early blight"], description="Четимо име")
    plant: str = Field(..., examples=["Tomato"])
    is_healthy: bool = Field(..., examples=[False])
    probability: float = Field(..., ge=0.0, le=1.0, examples=[0.93])


class PredictResponse(BaseModel):
    filename: str | None = Field(None, examples=["leaf.jpg"])
    predictions: list[Prediction] = Field(..., description="Top-k, подредени по вероятност (низходящо)")
    inference_ms: float = Field(..., examples=[42.7], description="Време само за модела, в милисекунди")
    model_name: str = Field(..., examples=["plant_efficientnetb0"])


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool
    model_name: str | None = None
    num_classes: int | None = None
    version: str


class ClassesResponse(BaseModel):
    num_classes: int
    class_names: list[str]


class ErrorResponse(BaseModel):
    detail: str
