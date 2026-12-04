"""Единый список признаков: используется и при обучении, и в API."""

TARGET = "SalePrice"

NUMERIC = [
    "OverallQual",   # общее качество материалов и отделки (1-10)
    "OverallCond",   # общее состояние (1-10)
    "GrLivArea",     # жилая площадь над землёй, кв. футы
    "TotalBsmtSF",   # площадь подвала, кв. футы
    "GarageCars",    # вместимость гаража (машин)
    "GarageArea",    # площадь гаража, кв. футы
    "YearBuilt",     # год постройки
    "YearRemodAdd",  # год ремонта/реконструкции
    "FullBath",      # полных ванных комнат
    "TotRmsAbvGrd",  # комнат над землёй
    "Fireplaces",    # каминов
    "LotArea",       # площадь участка, кв. футы
    "BedroomAbvGr",  # спален
]

CATEGORICAL = [
    "Neighborhood",  # район
    "KitchenQual",   # качество кухни: Ex/Gd/TA/Fa/Po
    "ExterQual",     # качество внешней отделки: Ex/Gd/TA/Fa/Po
    "BldgType",      # тип здания: 1Fam/2fmCon/Duplex/TwnhsE/Twnhs
]

ALL_FEATURES = NUMERIC + CATEGORICAL
