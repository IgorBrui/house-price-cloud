"""Скачивает House Prices (Ames) с OpenML без регистрации и сохраняет в data/train.csv.
Это тот же набор, что на Kaggle House Prices (train.csv, 1460 строк, 81 столбец).
Если вы скачали train.csv с Kaggle вручную — этот скрипт не нужен."""
from pathlib import Path
from sklearn.datasets import fetch_openml

Path("data").mkdir(exist_ok=True)
df = fetch_openml(data_id=42165, as_frame=True).frame
print("Размер:", df.shape, "| есть SalePrice:", "SalePrice" in df.columns)
df.to_csv("data/train.csv", index=False)
print("Сохранено: data/train.csv")
