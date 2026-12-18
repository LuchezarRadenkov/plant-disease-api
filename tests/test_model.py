"""Unit тестове само за ML слоя (без HTTP)."""
import json

import numpy as np
import pytest

from app.model import InvalidImageError, PlantDiseaseModel, load_class_names, pretty
from tests.conftest import image_bytes


@pytest.fixture(scope="module")
def model(dummy_model_files):
    return PlantDiseaseModel(*dummy_model_files)


def test_pretty():
    assert pretty("Tomato___Early_blight") == "Tomato: Early blight"
    assert pretty("Corn_(maize)___healthy") == "Corn (maize): healthy"


def test_load_class_names_dict_and_list(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"class_names": ["a", "b"], "img_size": 224}))
    assert load_class_names(p) == (["a", "b"], 224)
    p.write_text(json.dumps(["a", "b"]))
    assert load_class_names(p) == (["a", "b"], None)


def test_preprocess_shape_and_range(model):
    x = model.preprocess(image_bytes(size=(100, 70)))
    assert x.shape == (1, 32, 32, 3)
    assert x.dtype == np.float32
    assert x.min() >= 0 and x.max() <= 255 and x.max() > 1  # 0..255, НЕ 0..1


def test_preprocess_invalid(model):
    with pytest.raises(InvalidImageError):
        model.preprocess(b"definitely not an image")


def test_predict_deterministic(model):
    data = image_bytes()
    a, _ = model.predict(data, top_k=4)
    b, _ = model.predict(data, top_k=4)
    assert [t.class_name for t in a] == [t.class_name for t in b]
    assert abs(sum(t.probability for t in a) - 1.0) < 1e-4  # всички класове -> сума 1


def test_class_count_mismatch_raises(dummy_model_files, tmp_path):
    model_path, _ = dummy_model_files
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"class_names": ["only", "three", "classes"]}))
    with pytest.raises(ValueError, match="изхода"):
        PlantDiseaseModel(model_path, bad)
