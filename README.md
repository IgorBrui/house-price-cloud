# Прогнозирование стоимости недвижимости в облаке (ЛР №5, вариант 3)

Регрессия на наборе Kaggle **House Prices** (Ridge vs Gradient Boosting, выбор по RMSE).
Пайплайн: **данные в S3-бакете → обучение на облачной ВМ → модель в бакете → REST-сервис FastAPI**.

Стек: Python 3.10+, scikit-learn, boto3, FastAPI. Облако: Backblaze B2 (S3-совместимое хранилище, 10 ГБ бесплатно)
и GitHub Codespaces (облачная ВМ, бесплатная квота 120 core-часов/мес).

## Структура
| Файл | Назначение |
|---|---|
| `download_data.py` | скачать train.csv (OpenML, без регистрации) — если нет файла с Kaggle |
| `upload_data.py` | загрузить `data/train.csv` в бакет (`raw/train.csv`) |
| `train.py` | читает данные из бакета, обучает Ridge и GradientBoosting, сохраняет лучшую модель и `metrics.json` в бакет |
| `app.py` | FastAPI: `GET /health`, `POST /predict` → `{"price": float}` |
| `benchmark.py` | 100 запросов, среднее и p95 латентности |
| `storage.py`, `features.py` | работа с S3 (boto3) и список признаков |

## Воспроизведение по шагам
1. Создайте бакет в Backblaze B2 (Private) и Application Key с доступом к нему.
2. Задайте переменные окружения (см. `.env.example`; в Codespaces — через *Settings → Secrets → Codespaces*). **Ключи в Git не коммитить.**
   `S3_ENDPOINT`, `S3_REGION`, `S3_KEY_ID`, `S3_SECRET`, `S3_BUCKET`
3. Установка: `pip install -r requirements.txt`
4. Данные: положите `train.csv` (Kaggle) в `data/` или выполните `python download_data.py`
5. Загрузка в облако: `python upload_data.py`
6. Обучение: `python train.py` (модель и метрики появятся в бакете в `models/`)
7. Сервис: `python -m uvicorn app:app --host 0.0.0.0 --port 8000`
8. Проверка:
   ```bash
   curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"OverallQual":7,"GrLivArea":1710,"GarageCars":2,"YearBuilt":2003,"Neighborhood":"CollgCr","KitchenQual":"Gd"}'
   ```
9. Латентность: `python benchmark.py http://localhost:8000` (или публичный URL)

Без переменной `S3_BUCKET` скрипты работают в локальном режиме (папка `local_bucket/`) — только для отладки.
