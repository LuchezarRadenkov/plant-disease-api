"""Зареждане на модела и inference.

Държим цялата ML логика тук, отделно от HTTP слоя (main.py).
Така можем да я тестваме самостоятелно и да сменим модела, без да пипаме API-то.
"""
from __future__ import annotations

import io
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Защита от "decompression bomb": малък файл, който се разархивира до огромна картинка.
Image.MAX_IMAGE_PIXELS = 40_000_000


class InvalidImageError(ValueError):
    """Файлът не е валидно изображение."""


def pretty(name: str) -> str:
    """'Tomato___Early_blight' -> 'Tomato: Early blight' (същото като в notebook-а)."""
    return name.replace("___", ": ").replace("_", " ")


def load_class_names(path: Path) -> tuple[list[str], int | None]:
    """Чете class_names.json.

    Notebook-ът записва dict {"class_names": [...], "img_size": 224, ...},
    но приемаме и обикновен списък, за да сме гъвкави.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None
    return list(data["class_names"]), data.get("img_size")


@dataclass
class Top:
    class_name: str
    probability: float


class PlantDiseaseModel:
    """Обвивка около Keras модела. Създава се ВЕДНЪЖ при старт на сървъра."""

    def __init__(self, model_path: Path, classes_path: Path):
        # Импортираме TF тук, а не най-горе: импортът е бавен (~секунди)
        # и така модулът се зарежда бързо, напр. в тестове, които не ползват модела.
        import keras

        t0 = time.perf_counter()
        self.model = keras.models.load_model(model_path, compile=False)  # compile=False: не ни трябват loss/optimizer
        self.class_names, meta_size = load_class_names(classes_path)

        # Размерът на входа: взимаме го от самия модел (най-надеждно), иначе от JSON-а.
        _, h, w, c = self.model.input_shape
        self.img_size = (int(h or meta_size or 224), int(w or meta_size or 224))
        if c != 3:
            raise ValueError(f"Очаквам RGB модел (3 канала), а моделът иска {c}")

        n_out = self.model.output_shape[-1]
        if n_out != len(self.class_names):
            raise ValueError(f"Моделът има {n_out} изхода, а class_names.json има {len(self.class_names)} класа")

        self.name = self.model.name
        self._warmup()
        logger.info("Model '%s' loaded in %.1fs: %d classes, input %s",
                    self.name, time.perf_counter() - t0, len(self.class_names), self.img_size)

    def _warmup(self) -> None:
        # Първото извикване на TF модел е бавно (построява графа). Правим го при старт,
        # за да не го "плати" първият реален потребител.
        self.model(np.zeros((1, *self.img_size, 3), dtype="float32"), training=False)

    # ---------- preprocessing ----------
    def preprocess(self, data: bytes) -> np.ndarray:
        """bytes -> масив [1, H, W, 3], float32, стойности 0..255.

        ВАЖНО: трябва да е СЪЩОТО като при обучението, иначе моделът "вижда" различни данни
        (training/serving skew). В notebook-а: decode -> RGB -> tf.image.resize (bilinear) -> 0..255.
        Нормализацията е вътре в модела, затова тук НЕ делим на 255.
        """
        import tensorflow as tf

        try:
            img = Image.open(io.BytesIO(data))
            img.load()  # реално декодира — хваща повредени файлове
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
            raise InvalidImageError("Файлът не може да се прочете като изображение") from e

        img = img.convert("RGB")  # PNG с прозрачност (RGBA), сиви (L), палитра (P) -> RGB
        arr = np.asarray(img, dtype="float32")
        arr = tf.image.resize(arr, self.img_size).numpy()  # същият resize като в обучението
        return arr[None, ...]  # добавяме batch измерение

    # ---------- inference ----------
    def predict(self, data: bytes, top_k: int = 3) -> tuple[list[Top], float]:
        x = self.preprocess(data)
        t0 = time.perf_counter()
        # model(x) вместо model.predict(x): за 1 картинка е по-бързо (без overhead за батчове/callbacks).
        probs = np.asarray(self.model(x, training=False))[0]
        ms = (time.perf_counter() - t0) * 1000
        k = min(top_k, len(probs))
        idx = np.argsort(probs)[::-1][:k]
        return [Top(self.class_names[i], float(probs[i])) for i in idx], ms
