# Plant Disease Classifier API (FastAPI + Docker)

[![CI](https://github.com/LuchezarRadenkov/plant-disease-api/actions/workflows/ci.yml/badge.svg)](https://github.com/LuchezarRadenkov/plant-disease-api/actions/workflows/ci.yml)

A production-style REST API that takes a photo of a leaf and returns the top-k plant diseases with probabilities. It serves the EfficientNetB0 model trained in [plant-disease-classifier](https://github.com/LuchezarRadenkov/plant-disease-classifier): the step from "a notebook" to "a service any program can call".

**Stack:** FastAPI · Pydantic · TensorFlow/Keras (CPU) · Docker · docker compose · pytest · GitHub Actions

```
POST /predict (image) ─► {"predictions": [{"label": "Tomato: Early blight", "probability": 0.93}, ...]}
```

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `200` when the model is loaded, `503` otherwise |
| `POST` | `/predict` | multipart upload (`file`) → top-k predictions, `?top_k=1..10` |
| `GET` | `/classes` | all class names |
| `GET` | `/docs` | Swagger UI |

Errors use meaningful status codes: `400` corrupt image, `413` too large (5 MB default), `415` unsupported type, `422` bad parameters, `503` model not loaded.

## Design decisions

- **Model loaded once** in the FastAPI `lifespan` hook, with a warm-up prediction; a missing model does not crash the server, `/health` reports it
- **Same preprocessing as training** (RGB 0..255, `tf.image.resize`) so there is no train/serve skew
- **Sync `def` endpoints** for CPU-bound inference, so FastAPI runs them in a thread pool instead of blocking the event loop
- **Pydantic schemas** as the API contract; config via environment variables
- **Slim image:** `python:3.12-slim`, `tensorflow-cpu`, non-root user, health check
- Measured locally: ~400 MB RAM, ~240 ms per image on CPU

## Run it

```bash
pip install -r requirements-dev.txt
python scripts/make_dummy_model.py      # or copy the real .keras + class_names.json into models/
uvicorn app.main:app --reload           # http://127.0.0.1:8000/docs

# or with Docker
docker compose up --build
curl -F "file=@leaf.jpg" "http://localhost:8000/predict?top_k=3"
```

## Tests and CI

24 pytest tests run against a small dummy model, so CI needs no real weights. GitHub Actions runs the tests, builds the Docker image and smoke-tests `/health` in the running container.

## Notes

- Model weights are not in git (see `models/README.md`); use Git LFS or the Hugging Face Hub for the real model.
- A detailed walkthrough in Bulgarian is in [docs/README.bg.md](docs/README.bg.md).

## Next steps

TFLite/ONNX to shrink the image, request batching, Prometheus metrics, deploy to a free tier (Render / Hugging Face Spaces).
