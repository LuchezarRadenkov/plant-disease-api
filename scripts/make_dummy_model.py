"""Създава МАЛЪК фалшив модел със същия "интерфейс" като истинския.

Защо: за да можеш да пуснеш и тестваш API-то / Docker веднага,
без да чакаш обучение в Colab. Предсказанията са безсмислени!

    python scripts/make_dummy_model.py                 # -> models/
    python scripts/make_dummy_model.py --out tmp_dir --size 32
"""
import argparse
import json
from pathlib import Path

CLASSES = ["Apple___Apple_scab", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy"]


def make_dummy_model(out_dir: Path, img_size: int = 64, seed: int = 0) -> tuple[Path, Path]:
    import keras
    from keras import layers

    keras.utils.set_random_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Същият вход като истинския модел: RGB, 0..255, нормализацията е вътре в модела.
    inputs = keras.Input((img_size, img_size, 3), name="image")
    x = layers.Rescaling(1 / 255.0)(inputs)
    x = layers.Conv2D(4, 3, activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="classifier")(x)
    model = keras.Model(inputs, outputs, name="dummy_plant_model")

    model_path = out_dir / "plant_disease_model.keras"
    classes_path = out_dir / "class_names.json"
    model.save(model_path)
    classes_path.write_text(json.dumps({"class_names": CLASSES, "img_size": img_size, "backbone": "dummy"}, indent=2))
    return model_path, classes_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models")
    ap.add_argument("--size", type=int, default=64)
    a = ap.parse_args()
    m, c = make_dummy_model(Path(a.out), a.size)
    print(f"Записах {m} и {c}")
