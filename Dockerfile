# ---------------------------------------------------------------
# Plant Disease API — Docker image
# python:3.12-slim = официален Python върху минимален Debian (~50 MB база)
# ---------------------------------------------------------------
FROM python:3.12-slim

# Python не пише .pyc файлове и не буферира stdout (логовете излизат веднага)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MODEL_PATH=/app/models/plant_disease_model.keras \
    CLASSES_PATH=/app/models/class_names.json \
    PORT=8000

WORKDIR /app

# 1) Първо САМО requirements -> Docker кешира този (бавен) слой.
#    Ако променяш само кода, pip install НЕ се изпълнява наново.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) После кода (променя се често -> бърз rebuild)
COPY app/ ./app/
COPY scripts/ ./scripts/
# Моделът: копира се, ако е в models/. С docker-compose го монтираме отвън (volume).
COPY models/ ./models/

# 3) Сигурност: не пускаме процеса като root
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Docker сам проверява дали контейнерът е "здрав" (без curl — няма го в slim image-а)
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)" || exit 1

# 1 worker: всеки worker зарежда своя копие на модела в RAM.
# sh -c, за да може PORT да се смени от хостинга (Render/HF подават свой порт).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
