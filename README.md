# plant-disease-api

FastAPI service for the model from [plant-disease-classifier](https://github.com/LuchezarRadenkov/plant-disease-classifier). Upload a leaf photo, get the top-k predicted diseases.

```
POST /predict    image -> top-k labels with probabilities
GET  /health
GET  /classes
```

## Run

Put the trained `.keras` model and `class_names.json` in `models/` (or create a dummy one with `python scripts/make_dummy_model.py`).

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
# or
docker compose up --build

curl -F "file=@leaf.jpg" localhost:8000/predict
pytest
```
