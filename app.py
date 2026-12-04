"""REST-сервис предсказания цены дома. Модель при старте загружается из облачного хранилища.
Запуск: uvicorn app:app --host 0.0.0.0 --port 8000"""
import io
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

import storage
from features import ALL_FEATURES, CATEGORICAL

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Загрузка модели из:", storage.describe())
    state["model"] = joblib.load(io.BytesIO(storage.get_bytes("models/model.joblib")))
    yield


app = FastAPI(title="House price API", lifespan=lifespan)


class House(BaseModel):
    """Все поля необязательны: пропущенные значения заполняются в пайплайне (медиана / мода)."""
    OverallQual: Optional[float] = None
    OverallCond: Optional[float] = None
    GrLivArea: Optional[float] = None
    TotalBsmtSF: Optional[float] = None
    GarageCars: Optional[float] = None
    GarageArea: Optional[float] = None
    YearBuilt: Optional[float] = None
    YearRemodAdd: Optional[float] = None
    FullBath: Optional[float] = None
    TotRmsAbvGrd: Optional[float] = None
    Fireplaces: Optional[float] = None
    LotArea: Optional[float] = None
    BedroomAbvGr: Optional[float] = None
    Neighborhood: Optional[str] = None
    KitchenQual: Optional[str] = None
    ExterQual: Optional[str] = None
    BldgType: Optional[str] = None

    model_config = {"json_schema_extra": {"example": {
        "OverallQual": 7, "OverallCond": 5, "GrLivArea": 1710, "TotalBsmtSF": 856,
        "GarageCars": 2, "GarageArea": 548, "YearBuilt": 2003, "YearRemodAdd": 2003,
        "FullBath": 2, "TotRmsAbvGrd": 8, "Fireplaces": 0, "LotArea": 8450, "BedroomAbvGr": 3,
        "Neighborhood": "CollgCr", "KitchenQual": "Gd", "ExterQual": "Gd", "BldgType": "1Fam"}}}


class Price(BaseModel):
    price: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Price)
def predict(house: House):
    row = {k: (np.nan if v is None else v) for k, v in house.model_dump().items()}
    df = pd.DataFrame([row], columns=ALL_FEATURES)
    df[CATEGORICAL] = df[CATEGORICAL].astype(object)
    return {"price": round(float(state["model"].predict(df)[0]), 2)}
