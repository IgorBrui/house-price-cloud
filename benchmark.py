"""Замер латентности: 100 последовательных POST /predict, среднее и p95.
Использование: python benchmark.py https://<адрес-сервиса> [число_запросов]"""
import json
import statistics
import sys
import time

import numpy as np
import requests

base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100

payloads = [
    {"OverallQual": 7, "OverallCond": 5, "GrLivArea": 1710, "TotalBsmtSF": 856, "GarageCars": 2,
     "GarageArea": 548, "YearBuilt": 2003, "YearRemodAdd": 2003, "FullBath": 2, "TotRmsAbvGrd": 8,
     "Fireplaces": 0, "LotArea": 8450, "BedroomAbvGr": 3, "Neighborhood": "CollgCr",
     "KitchenQual": "Gd", "ExterQual": "Gd", "BldgType": "1Fam"},
    {"OverallQual": 5, "OverallCond": 6, "GrLivArea": 1262, "TotalBsmtSF": 1262, "GarageCars": 2,
     "GarageArea": 460, "YearBuilt": 1976, "YearRemodAdd": 1976, "FullBath": 2, "TotRmsAbvGrd": 6,
     "Fireplaces": 1, "LotArea": 9600, "BedroomAbvGr": 3, "Neighborhood": "Veenker",
     "KitchenQual": "TA", "ExterQual": "TA", "BldgType": "1Fam"},
    {"OverallQual": 9, "OverallCond": 5, "GrLivArea": 2400, "TotalBsmtSF": 1500, "GarageCars": 3,
     "GarageArea": 800, "YearBuilt": 2008, "YearRemodAdd": 2008, "FullBath": 3, "TotRmsAbvGrd": 10,
     "Fireplaces": 2, "LotArea": 12000, "BedroomAbvGr": 4, "Neighborhood": "NridgHt",
     "KitchenQual": "Ex", "ExterQual": "Ex", "BldgType": "1Fam"},
]

s = requests.Session()
print("Пример ответа:", s.post(f"{base}/predict", json=payloads[0], timeout=60).json())
for _ in range(5):  # прогрев (первые запросы медленнее: установка соединения, «просыпание» сервиса)
    s.post(f"{base}/predict", json=payloads[0], timeout=60)

times = []
for i in range(n):
    t0 = time.perf_counter()
    r = s.post(f"{base}/predict", json=payloads[i % len(payloads)], timeout=60)
    times.append((time.perf_counter() - t0) * 1000)
    r.raise_for_status()

res = {
    "url": base, "requests": n,
    "mean_ms": round(statistics.mean(times), 1),
    "median_ms": round(statistics.median(times), 1),
    "p95_ms": round(float(np.percentile(times, 95)), 1),
    "min_ms": round(min(times), 1), "max_ms": round(max(times), 1),
}
print(json.dumps(res, ensure_ascii=False, indent=2))
json.dump(res, open("benchmark_result.json", "w"), ensure_ascii=False, indent=2)
