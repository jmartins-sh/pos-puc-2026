from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import date, datetime
from predict import predict, get_stores, get_items
from db import init_db, get_lag_features, record_sale

app = FastAPI(title="Demand Prediction ML Service")

init_db()


class PredictRequest(BaseModel):
    store_id: str
    item_id: str
    price: float
    promo: int
    date: str | None = None  # ISO format (YYYY-MM-DD), default = hoje


class PredictResponse(BaseModel):
    predicted_sales: float
    date: str
    lag_features: dict


class RecordSaleRequest(BaseModel):
    store_id: str
    item_id: str
    date: str
    sales: float
    price: float | None = None
    promo: int | None = None


@app.post("/predict", response_model=PredictResponse)
def make_prediction(req: PredictRequest):
    try:
        ref_date = req.date or date.today().isoformat()
        dt = datetime.fromisoformat(ref_date)

        weekday = dt.isoweekday()
        month = dt.month
        year = dt.year
        day = dt.day
        is_weekend = 1 if weekday >= 6 else 0
        price_x_promo = req.price * req.promo

        lags = get_lag_features(req.store_id, req.item_id, ref_date)

        result = predict(
            store_id=req.store_id,
            item_id=req.item_id,
            price=req.price,
            promo=req.promo,
            weekday=weekday,
            month=month,
            year=year,
            day=day,
            is_weekend=is_weekend,
            price_x_promo=price_x_promo,
            **lags,
        )

        return PredictResponse(predicted_sales=result, date=ref_date, lag_features=lags)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/record-sale")
def record_sale_endpoint(req: RecordSaleRequest):
    record_sale(req.store_id, req.item_id, req.date, req.sales, req.price, req.promo)
    return {"status": "ok", "message": f"Venda registrada: {req.store_id}/{req.item_id} em {req.date}"}


@app.get("/stores")
def list_stores():
    return get_stores()


@app.get("/items")
def list_items():
    return get_items()


@app.get("/health")
def health():
    return {"status": "ok"}
