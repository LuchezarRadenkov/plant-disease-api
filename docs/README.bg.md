# 🌿 Plant Disease Classifier API

REST API, което приема снимка на лист и връща **top-3 болести с вероятности**.
Моделът е EfficientNetB0 (transfer learning върху PlantVillage, 38 класа) от
проекта `plant_disease/`. Тук го превръщаме от notebook в **услуга**, която
всяка програма може да извика по HTTP.

**Стек:** FastAPI · Pydantic · TensorFlow/Keras (CPU) · pytest · Docker · GitHub Actions

```
POST /predict  (снимка)  ──►  { "predictions": [ {"label": "Tomato: Early blight", "probability": 0.93}, ... ] }
```

---

## Съдържание
1. [Какво има в проекта](#1-какво-има-в-проекта)
2. [Как работи (обяснено)](#2-как-работи-обяснено)
3. [Пускане локално на Windows (без Docker)](#3-пускане-локално-на-windows-без-docker)
4. [Пускане с Docker](#4-пускане-с-docker)
5. [Как се вика API-то (curl, Python, браузър)](#5-как-се-вика-api-то)
6. [Тестове](#6-тестове)
7. [CI с GitHub Actions](#7-ci-с-github-actions)
8. [Безплатен хостинг](#8-безплатен-хостинг-по-желание)
9. [Чести проблеми](#9-чести-проблеми)
10. [Какво да кажеш на интервю](#10-какво-да-кажеш-на-интервю)

---

## 1. Какво има в проекта

```
model_api/
├── app/
│   ├── main.py        # HTTP слоят: endpoints, валидация, логове
│   ├── model.py       # ML слоят: зареждане на модела, preprocessing, predict
│   ├── schemas.py     # Pydantic схеми = "договорът" на API-то
│   └── config.py      # настройки от environment variables
├── models/            # ТУК слагаш .keras + class_names.json от Colab
├── scripts/
│   └── make_dummy_model.py   # малък фалшив модел за проби и тестове
├── tests/             # pytest: 24 теста, вървят БЕЗ истинския модел
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
├── requirements.txt       # за продукция (влиза в Docker)
└── requirements-dev.txt   # + pytest, за разработка
```

### Endpoints

| Метод | Път | Какво прави |
|---|---|---|
| `GET`  | `/health`  | `200 {"status":"ok"}` ако моделът е зареден, иначе `503` |
| `POST` | `/predict` | качваш снимка (поле `file`) → top-k предсказания. `?top_k=5` по желание (1–10) |
| `GET`  | `/classes` | списък с всички класове |
| `GET`  | `/docs`    | автоматична интерактивна документация (Swagger UI) |

### Кодове за грешка (и защо)

| Код | Кога |
|---|---|
| `400` | празен или повреден файл |
| `413` | файлът е над лимита (по подразбиране 5 MB) |
| `415` | не е картинка (позволени: JPEG, PNG, WebP, BMP) |
| `422` | липсва `file` или `top_k` е извън 1–10 (FastAPI го прави сам) |
| `503` | моделът не е зареден |

Правилните HTTP кодове са важни: клиентът разбира *какво* е сгрешил, без да чете текста.

---

## 2. Как работи (обяснено)

### 2.1 Моделът се зарежда ВЕДНЪЖ
В `main.py` има `lifespan` функция. Тя се изпълнява при старт на сървъра:
зарежда модела в паметта и прави едно "загряващо" предсказание (warm-up).
Ако зареждахме модела при всяка заявка, всяко извикване щеше да е 2+ секунди.

Ако моделът липсва, сървърът **не пада**: `/health` връща `503` и в лога пише
защо. Така в Docker/облака веднага се вижда проблемът.

### 2.2 Preprocessing = същото като при обучението
Най-честата грешка при deploy е **training/serving skew**: в продукция
картинката се обработва малко различно от обучението и точността пада, без
никаква грешка. Затова `model.py` прави точно каквото прави notebook-ът:

1. декодира картинката (Pillow) и я конвертира в **RGB** (PNG с прозрачност, черно-бели → RGB);
2. `tf.image.resize` до 224×224 (bilinear, като в обучението);
3. стойности **0..255**, *без* деление на 255 — нормализацията е вътре в модела.

### 2.3 Защо `def predict`, а не `async def`?
Inference-ът е тежко CPU смятане. Ако endpoint-ът е `async def`, той блокира
event loop-а и целият сървър "замръзва" докато моделът смята. За обикновен
`def` FastAPI го пуска в отделна нишка (threadpool), така `/health` и другите
заявки продължават да отговарят.

### 2.4 Валидация на входа
- проверка на `Content-Type`;
- четем най-много `limit + 1` байта (не зареждаме 2 GB файл в RAM-а);
- `Image.MAX_IMAGE_PIXELS` пази от "decompression bomb" (малък файл → гигантска картинка);
- `top_k` се валидира автоматично от FastAPI (`Query(ge=1, le=10)`).

### 2.5 Логове
Всяка заявка се логва с метод, път, статус, време и `request id`
(връща се и в header `x-request-id`). При `/predict` се логва и top-1 класът.
В Docker логовете се виждат с `docker compose logs -f`.

### 2.6 Конфигурация чрез environment variables

| Променлива | По подразбиране |
|---|---|
| `MODEL_PATH` | `models/plant_disease_model.keras` |
| `CLASSES_PATH` | `models/class_names.json` |
| `TOP_K` | `3` |
| `MAX_UPLOAD_MB` | `5` |
| `LOG_LEVEL` | `INFO` |
| `PORT` (само Docker) | `8000` |

---

## 3. Пускане локално на Windows (без Docker)

Трябва ти **Python 3.12** (python.org → при инсталация отметни *Add python.exe to PATH*).
Командите са за **PowerShell**.

```powershell
cd C:\път\до\model_api

# 1) виртуална среда (изолира пакетите на проекта)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# ако PowerShell откаже: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2) пакети (~600 MB, TensorFlow е голям)
pip install -r requirements-dev.txt

# 3) модел
#    а) истинският: от Colab свали outputs/plant_disease_model.keras и
#       outputs/class_names.json и ги сложи в папка models\
#    б) или фалшив за проба:
python scripts\make_dummy_model.py

# 4) старт
uvicorn app.main:app --reload
```

Отвори в Chrome **http://localhost:8000/docs** → `POST /predict` → *Try it out* →
избери снимка → *Execute*. Това е най-лесният начин да го пробваш.

> `--reload` рестартира сървъра при промяна в кода. Само за разработка!

### Как да свалиш модела от Colab
В края на notebook-а, в нова клетка:
```python
from google.colab import files
files.download("outputs/plant_disease_model.keras")
files.download("outputs/class_names.json")
```
Провери и версията: `import keras; print(keras.__version__)`. Ако в Colab е
**по-нова** от тази в `requirements.txt`, вдигни `tensorflow-cpu` до
съответната версия (по-нов `.keras` файл понякога не се чете от по-стар Keras).

---

## 4. Пускане с Docker

Инсталирай **Docker Desktop for Windows** (ползва WSL2; инсталаторът ще те
води). След инсталацията го стартирай и изчакай да пише *Engine running*.

```powershell
cd C:\път\до\model_api
# моделът трябва да е в models\ (истинският или фалшивият от стъпка 3)
docker compose up --build
```

Първият build е ~3–5 минути (тегли TensorFlow). После → **http://localhost:8000/docs**.

```powershell
docker compose ps          # трябва да пише (healthy) след ~30 сек
docker compose logs -f     # логовете на живо
docker compose down        # спиране
```

### Какво прави Dockerfile-ът (накратко)
- `python:3.12-slim` — малка базова система;
- първо копира **само** `requirements.txt` и инсталира → Docker кешира този слой,
  така при промяна в кода rebuild-ът е секунди, а не минути;
- `tensorflow-cpu` вместо `tensorflow` — без GPU библиотеки, много по-малко;
- пуска процеса като **не-root** потребител (сигурност);
- `HEALTHCHECK` — Docker сам вика `/health` на всеки 30 сек.

В `docker-compose.yml` папката `models/` е **монтирана отвън** (volume).
Смениш ли модела, стига `docker compose restart` — без rebuild.

Без compose (еквивалентно):
```powershell
docker build -t plant-disease-api .
docker run -p 8000:8000 -v ${PWD}/models:/app/models:ro plant-disease-api
```

---

## 5. Как се вика API-то

### curl (PowerShell)
В PowerShell пиши **`curl.exe`**, не `curl` (в Windows PowerShell 5.1 `curl` е
псевдоним на друга команда).

```powershell
curl.exe http://localhost:8000/health

curl.exe -X POST "http://localhost:8000/predict" -F "file=@C:\снимки\leaf.jpg"

curl.exe -X POST "http://localhost:8000/predict?top_k=5" -F "file=@leaf.jpg"
```

Пример за отговор:
```json
{
  "filename": "leaf.jpg",
  "predictions": [
    {"class_name": "Tomato___Early_blight", "label": "Tomato: Early blight", "plant": "Tomato", "is_healthy": false, "probability": 0.931},
    {"class_name": "Tomato___Late_blight",  "label": "Tomato: Late blight",  "plant": "Tomato", "is_healthy": false, "probability": 0.052},
    {"class_name": "Tomato___healthy",      "label": "Tomato: healthy",      "plant": "Tomato", "is_healthy": true,  "probability": 0.009}
  ],
  "inference_ms": 240.5,
  "model_name": "plant_efficientnetb0"
}
```

### Python
```python
import requests
with open("leaf.jpg", "rb") as f:
    r = requests.post("http://localhost:8000/predict", files={"file": ("leaf.jpg", f, "image/jpeg")})
print(r.json()["predictions"][0])
```

---

## 6. Тестове

```powershell
pytest            # 24 теста, ~10 сек
pytest -v         # с имената на тестовете
```

Тестовете **не** ползват истинския модел: `tests/conftest.py` създава малък
фалшив Keras модел (32×32, 4 класа) с **същия интерфейс**. Така тестовете са
бързи и вървят навсякъде (вкл. в GitHub Actions), а проверяват всичко
около модела: формата на отговора, сортирането, валидацията, грешките.

| Файл | Какво тества |
|---|---|
| `tests/test_api.py` | HTTP: `/health`, `/predict` (JPEG/PNG/RGBA/сиво/WebP), `top_k`, 400/413/415/422/503 |
| `tests/test_model.py` | ML слоя: preprocessing (форма, обхват 0..255), детерминизъм, несъответствие брой класове |

---

## 7. CI с GitHub Actions

`.github/workflows/ci.yml` се пуска при всеки `push` в `main` и при pull request:
1. инсталира зависимостите и пуска `pytest`;
2. ако минат → build-ва Docker image-а с фалшив модел и проверява, че `/health` отговаря.

Зелената отметка ✅ в GitHub показва на работодателя, че кодът е тестван автоматично.
За да го включиш, просто качи проекта в GitHub репо (моделите са в `.gitignore`).

---

## 8. Безплатен хостинг (по желание)

Измерено с модел с размера на EfficientNetB0 (38 класа) в Docker на 4 CPU:
**~400 MB RAM**, **~240 ms** на снимка, зареждане ~2 сек.

| Вариант | Плюсове | Внимание |
|---|---|---|
| **Hugging Face Spaces** (Docker) | популярно в ML общността, добре изглежда в CV | през 2026 HF промени условията за безплатни Spaces; провери дали Docker Space на *CPU basic* още е безплатен за твоя акаунт. Порт по подразбиране 7860 → сложи `app_port: 8000` в README-то на Space-а или `PORT=7860` |
| **Render** (Web Service от Docker) | свързваш GitHub репото и deploy-ва сам | free услугата "заспива" след 15 мин без трафик, първата заявка после чака ~1 мин; RAM-ът на free плана е малък (около 512 MB), а нашите ~400 MB са на ръба |

**Моделът в облака:** не е в git, затова или (а) го качи в Hugging Face Hub
и го свали при build, или (б) махни `models/*.keras` от `.gitignore` за това репо
(17 MB е ОК за git) — най-лесно.

**Как да намалиш RAM/размера** (добра следваща стъпка): конвертирай модела
в **TFLite** (`tf.lite.TFLiteConverter`) и ползвай само `ai-edge-litert`
вместо целия TensorFlow — image-ът пада от ~2 GB на ~300 MB.

> Нищо не е качено никъде. Всичко по-горе са стъпки, които правиш ти.

---

## 9. Чести проблеми

| Симптом | Причина / решение |
|---|---|
| `/health` → 503 `model_not_loaded` | няма файлове в `models\` или имената са различни. Виж `docker compose logs` |
| `Моделът има 38 изхода, а class_names.json има 4 класа` | смесил си фалшивия JSON с истинския модел — свали и двата файла от един и същ Colab run |
| Грешка при `load_model` за непознат слой/версия | Keras в Colab е по-нов → вдигни `tensorflow-cpu` в `requirements.txt` |
| `curl: Invoke-WebRequest...` | ползвай `curl.exe` |
| Docker: `port is already allocated` | нещо друго ползва 8000 → в compose смени на `"8080:8000"` |
| Странно ниска точност на реални снимки | PlantVillage са снимки на лист на еднакъв фон; снимки от полето изглеждат различно (domain shift) — това не е бъг в API-то |

---

## 10. Какво да кажеш на интервю

- "Отделих **ML логиката** (`model.py`) от **HTTP слоя** (`main.py`) — мога да сменя модела или фреймуърка без да пипам API-то."
- "Моделът се зарежда **веднъж** при старт с warm-up; inference-ът е в **threadpool**, за да не блокира event loop-а."
- "Preprocessing-ът повтаря обучението 1:1, за да избегна **training/serving skew**."
- "Входът се валидира (тип, размер, повредени файлове) и API-то връща **правилни HTTP кодове**."
- "Тестовете ползват **фалшив модел**, затова вървят за секунди в **CI**."
- "Docker image: slim база, **кеширане на слоеве**, не-root потребител, `HEALTHCHECK`, модел чрез volume."
- Следващи стъпки, които знам как да направя: TFLite за по-малък image, батчване на заявки, мониторинг на разпределението на предсказанията (data drift), API ключ / rate limiting.
