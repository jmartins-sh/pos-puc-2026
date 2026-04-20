import joblib
import numpy as np
import os

MODEL_DIR = os.path.dirname(__file__)

_model = None
_le_store = None
_le_item = None


def _load():
    global _model, _le_store, _le_item
    if _model is None:
        _model = joblib.load(os.path.join(MODEL_DIR, 'model_v3.pkl'))
        _le_store = joblib.load(os.path.join(MODEL_DIR, 'le_store_v3.pkl'))
        _le_item = joblib.load(os.path.join(MODEL_DIR, 'le_item_v3.pkl'))


def get_stores():
    _load()
    return list(_le_store.classes_)


def get_items():
    _load()
    return list(_le_item.classes_)


def predict(store_id: str, item_id: str, price: float, promo: int,
            weekday: int, month: int, year: int, day: int,
            is_weekend: int, price_x_promo: float,
            sales_lag_7d: float, sales_lag_14d: float, sales_lag_30d: float,
            sales_rolling_mean_7d: float, sales_rolling_mean_30d: float) -> float:
    _load()
    store_encoded = _le_store.transform([store_id])[0]
    item_encoded = _le_item.transform([item_id])[0]
    X = np.array([[
        store_encoded, item_encoded, price, promo, weekday, month,
        year, day, is_weekend, price_x_promo,
        sales_lag_7d, sales_lag_14d, sales_lag_30d,
        sales_rolling_mean_7d, sales_rolling_mean_30d,
    ]])
    prediction = _model.predict(X)[0]
    return round(float(prediction), 2)
