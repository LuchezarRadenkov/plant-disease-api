"""HTTP слоят: FastAPI приложение.

Стартиране локално:  uvicorn app.main:app --reload
Документация:        http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse

from . import __version__
from .config import Settings, get_settings
from .model import InvalidImageError, PlantDiseaseModel, pretty
from .schemas import ClassesResponse, ErrorResponse, HealthResponse, Prediction, PredictResponse

logger = logging.getLogger("model_api")

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


def create_app(settings: Settings | None = None) -> FastAPI:
    """App factory: позволява в тестовете да подадем други настройки (напр. тестов модел)."""
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Изпълнява се ВЕДНЪЖ при старт -> моделът се зарежда веднъж, не на всяка заявка.
        app.state.model = None
        try:
            app.state.model = PlantDiseaseModel(settings.model_path, settings.classes_path)
        except Exception:
            # Не "чупим" сървъра: /health ще върне 503 и ще се види ясно какво не е наред.
            logger.exception("Failed to load model from %s", settings.model_path)
        yield
        logger.info("Shutting down")

    app = FastAPI(
        title="Plant Disease Classifier API",
        description="Качи снимка на лист -> top-k болести с вероятности. Модел: EfficientNetB0 (transfer learning, PlantVillage).",
        version=__version__,
        lifespan=lifespan,
    )

    # --- middleware: лог за всяка заявка + request id ---
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        rid = request.headers.get("x-request-id", uuid.uuid4().hex[:8])
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t0) * 1000
        response.headers["x-request-id"] = rid
        logger.info("rid=%s %s %s -> %d (%.1f ms)", rid, request.method, request.url.path, response.status_code, ms)
        return response

    def get_model() -> PlantDiseaseModel:
        model = app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="Моделът не е зареден. Виж логовете на сървъра.")
        return model

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    def health():
        """Liveness/readiness проверка — ползва се от Docker HEALTHCHECK и от хостинга."""
        model = app.state.model
        body = HealthResponse(
            status="ok" if model else "model_not_loaded",
            model_loaded=model is not None,
            model_name=model.name if model else None,
            num_classes=len(model.class_names) if model else None,
            version=__version__,
        )
        return JSONResponse(body.model_dump(), status_code=200 if model else 503)

    @app.get("/classes", response_model=ClassesResponse, responses={503: {"model": ErrorResponse}})
    def classes():
        model = get_model()
        return ClassesResponse(num_classes=len(model.class_names), class_names=model.class_names)

    # ВНИМАНИЕ: `def`, а не `async def`. Inference-ът е CPU-тежък и блокиращ.
    # За обикновен `def` FastAPI го пуска в отделна нишка (threadpool), така сървърът
    # продължава да отговаря на други заявки (напр. /health), докато моделът смята.
    @app.post(
        "/predict",
        response_model=PredictResponse,
        responses={
            400: {"model": ErrorResponse, "description": "Празен или повреден файл"},
            413: {"model": ErrorResponse, "description": "Файлът е твърде голям"},
            415: {"model": ErrorResponse, "description": "Неподдържан тип файл"},
            503: {"model": ErrorResponse, "description": "Моделът не е зареден"},
        },
    )
    def predict(
        file: UploadFile = File(..., description="Снимка на лист (JPEG/PNG/WebP/BMP)"),
        top_k: int = Query(settings.top_k, ge=1, le=10, description="Колко предсказания да върне"),
    ):
        model = get_model()

        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(415, f"Неподдържан тип '{file.content_type}'. Позволени: {sorted(ALLOWED_TYPES)}")

        # Четем най-много limit+1 байта: така не зареждаме гигантски файл в паметта.
        data = file.file.read(settings.max_upload_bytes + 1)
        if not data:
            raise HTTPException(400, "Празен файл")
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"Файлът е над {settings.max_upload_mb:g} MB")

        try:
            top, ms = model.predict(data, top_k=top_k)
        except InvalidImageError as e:
            raise HTTPException(400, str(e)) from e

        logger.info("predict file=%s top1=%s p=%.3f model_ms=%.1f",
                    file.filename, top[0].class_name, top[0].probability, ms)
        return PredictResponse(
            filename=file.filename,
            predictions=[
                Prediction(
                    class_name=t.class_name,
                    label=pretty(t.class_name),
                    plant=t.class_name.split("___")[0].replace("_", " "),
                    is_healthy="healthy" in t.class_name.lower(),
                    probability=round(t.probability, 6),
                )
                for t in top
            ],
            inference_ms=round(ms, 2),
            model_name=model.name,
        )

    return app


app = create_app()
