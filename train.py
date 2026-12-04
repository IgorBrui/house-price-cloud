"""Обучение: читает данные из облачного хранилища, обучает Ridge и GradientBoosting,
выбирает лучшую модель по RMSE на тесте, сохраняет модель и метрики обратно в хранилище."""
import io
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import storage
from features import ALL_FEATURES, CATEGORICAL, NUMERIC, TARGET

SEED = 42


def make_pipeline(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ])
    pipe = Pipeline([("prep", prep), ("model", model)])
    # цена имеет скошенное распределение -> обучаем на log1p(цены), предсказываем уже в долларах
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


def main():
    print("Хранилище:", storage.describe())
    df = pd.read_csv(io.BytesIO(storage.get_bytes("raw/train.csv")))
    print("Данные прочитаны из хранилища:", df.shape)

    df = df.dropna(subset=[TARGET])
    X, y = df[ALL_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"train: {len(X_tr)}, test: {len(X_te)}")

    results, fitted = {}, {}

    # --- Ridge (подбор alpha по 5-fold CV) ---
    t0 = time.time()
    grid = GridSearchCV(make_pipeline(Ridge()),
                        {"regressor__model__alpha": [0.1, 1, 3, 10, 30, 100]},
                        cv=5, scoring="neg_root_mean_squared_error")
    grid.fit(X_tr, y_tr)
    fitted["Ridge"] = grid.best_estimator_
    results["Ridge"] = {**evaluate(grid.best_estimator_, X_te, y_te),
                        "params": {"alpha": grid.best_params_["regressor__model__alpha"]},
                        "fit_seconds": round(time.time() - t0, 1)}

    # --- Gradient Boosting ---
    t0 = time.time()
    gb_params = dict(n_estimators=500, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED)
    gb = make_pipeline(GradientBoostingRegressor(**gb_params)).fit(X_tr, y_tr)
    fitted["GradientBoosting"] = gb
    results["GradientBoosting"] = {**evaluate(gb, X_te, y_te), "params": gb_params,
                                   "fit_seconds": round(time.time() - t0, 1)}

    print("\n=== Результаты на тестовой выборке ===")
    for name, r in results.items():
        print(f"{name:<18} RMSE={r['rmse']:>10.0f}  MAE={r['mae']:>9.0f}  R2={r['r2']:.4f}  ({r['fit_seconds']} c)")

    best = min(results, key=lambda n: results[n]["rmse"])
    ok = results[best]["r2"] >= 0.80
    print(f"\nЛучшая модель по RMSE: {best}")
    print(f"Критерий R2 >= 0.80: {'ВЫПОЛНЕН' if ok else 'НЕ ВЫПОЛНЕН'} (R2 = {results[best]['r2']:.4f})")

    buf = io.BytesIO()
    joblib.dump(fitted[best], buf)
    storage.put_bytes("models/model.joblib", buf.getvalue())

    report = {
        "best_model": best, "criterion_r2_ge_0.80": ok, "models": results,
        "n_train": len(X_tr), "n_test": len(X_te), "features": ALL_FEATURES,
        "sklearn": sklearn.__version__, "python": platform.python_version(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "storage": storage.describe(),
    }
    storage.put_bytes("models/metrics.json", json.dumps(report, ensure_ascii=False, indent=2).encode())
    print("\nМодель и метрики сохранены в хранилище:")
    for key, size in storage.list_keys("models/"):
        print(f"  {key:<24} {size:>10} байт")


if __name__ == "__main__":
    main()
