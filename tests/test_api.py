from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import image_bytes, make_settings


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["num_classes"] == 4


def test_classes(client, classes):
    r = client.get("/classes")
    assert r.status_code == 200
    assert r.json()["class_names"] == classes


def test_predict_returns_top3_sorted(client, classes):
    r = client.post("/predict", files={"file": ("leaf.png", image_bytes(), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    preds = body["predictions"]
    assert len(preds) == 3
    probs = [p["probability"] for p in preds]
    assert probs == sorted(probs, reverse=True)          # низходящо
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert sum(probs) <= 1.0 + 1e-5                       # softmax: top-3 сумата е <= 1
    assert all(p["class_name"] in classes for p in preds)
    assert body["filename"] == "leaf.png"
    assert body["inference_ms"] >= 0
    assert r.headers.get("x-request-id")


def test_predict_human_readable_fields(client):
    r = client.post("/predict?top_k=4", files={"file": ("leaf.png", image_bytes(), "image/png")})
    preds = {p["class_name"]: p for p in r.json()["predictions"]}
    assert preds["Tomato___Early_blight"]["label"] == "Tomato: Early blight"
    assert preds["Tomato___Early_blight"]["plant"] == "Tomato"
    assert preds["Tomato___healthy"]["is_healthy"] is True
    assert preds["Apple___Apple_scab"]["is_healthy"] is False


@pytest.mark.parametrize("k", [1, 4])
def test_top_k_param(client, k):
    r = client.post(f"/predict?top_k={k}", files={"file": ("a.png", image_bytes(), "image/png")})
    assert len(r.json()["predictions"]) == k


def test_top_k_out_of_range(client):
    r = client.post("/predict?top_k=0", files={"file": ("a.png", image_bytes(), "image/png")})
    assert r.status_code == 422  # FastAPI валидира query параметъра автоматично


@pytest.mark.parametrize("fmt,mode,ctype", [
    ("JPEG", "RGB", "image/jpeg"),
    ("PNG", "RGBA", "image/png"),   # прозрачност -> конвертира се до RGB
    ("PNG", "L", "image/png"),      # черно-бяла
    ("WEBP", "RGB", "image/webp"),
])
def test_predict_various_formats(client, fmt, mode, ctype):
    r = client.post("/predict", files={"file": (f"x.{fmt.lower()}", image_bytes(fmt, mode), ctype)})
    assert r.status_code == 200, r.text


def test_rejects_wrong_content_type(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_corrupted_image(client):
    r = client.post("/predict", files={"file": ("bad.jpg", b"\xff\xd8\xff not really a jpeg", "image/jpeg")})
    assert r.status_code == 400


def test_rejects_empty_file(client):
    r = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400


def test_rejects_too_large(client):
    big = b"\x89PNG" + b"0" * (1024 * 1024 + 10)  # лимитът в тестовете е 1 MB
    r = client.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_missing_file_field(client):
    r = client.post("/predict")
    assert r.status_code == 422


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/docs"


def test_missing_model_gives_503(tmp_path: Path):
    app = create_app(make_settings(tmp_path / "nope.keras", tmp_path / "nope.json"))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        r = c.post("/predict", files={"file": ("a.png", image_bytes(), "image/png")})
        assert r.status_code == 503
