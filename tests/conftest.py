"""Общи fixtures за тестовете.

Ключовата идея: тестовете НЕ зависят от истинския (голям) модел.
Създаваме малък фалшив модел веднъж за цялата сесия (scope="session").
"""
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from scripts.make_dummy_model import CLASSES, make_dummy_model


@pytest.fixture(scope="session")
def dummy_model_files(tmp_path_factory) -> tuple[Path, Path]:
    return make_dummy_model(tmp_path_factory.mktemp("model"), img_size=32)


def make_settings(model_path: Path, classes_path: Path, **kw) -> Settings:
    base = dict(model_path=model_path, classes_path=classes_path, top_k=3, max_upload_mb=1, log_level="WARNING")
    base.update(kw)
    return Settings(**base)


@pytest.fixture(scope="session")
def client(dummy_model_files):
    app = create_app(make_settings(*dummy_model_files))
    with TestClient(app) as c:  # `with` пуска lifespan -> моделът се зарежда
        yield c


@pytest.fixture
def classes():
    return CLASSES


def image_bytes(fmt: str = "PNG", mode: str = "RGB", size=(50, 40)) -> bytes:
    rng = np.random.default_rng(0)
    channels = {"RGB": 3, "RGBA": 4}.get(mode)
    shape = (size[1], size[0], channels) if channels else (size[1], size[0])
    img = Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8), mode=mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
