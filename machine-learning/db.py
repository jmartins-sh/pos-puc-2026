import psycopg2
from datetime import date, timedelta

DB_CONFIG = {
    'host': 'localhost',
    'port': 5432,
    'dbname': 'demand_db',
    'user': 'demand',
    'password': 'demand123',
}


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sales (
            date       DATE NOT NULL,
            store_id   TEXT NOT NULL,
            item_id    TEXT NOT NULL,
            sales      REAL NOT NULL,
            price      REAL,
            promo      INTEGER,
            PRIMARY KEY (date, store_id, item_id)
        );
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_store_item_date
            ON sales(store_id, item_id, date);
    """)
    conn.commit()
    cur.close()
    conn.close()


def get_lag_features(store_id: str, item_id: str, reference_date: str) -> dict:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT date, sales FROM sales
        WHERE store_id = %s AND item_id = %s
          AND date BETWEEN %s::date - INTERVAL '30 days' AND %s::date - INTERVAL '1 day'
        ORDER BY date
    """, (store_id, item_id, reference_date, reference_date))

    rows = cur.fetchall()
    cur.close()
    conn.close()

    sales_by_date = {r[0].isoformat() if isinstance(r[0], date) else r[0]: r[1] for r in rows}

    ref = date.fromisoformat(reference_date)

    def get_sale(days_ago):
        d = (ref - timedelta(days=days_ago)).isoformat()
        return sales_by_date.get(d)

    sales_lag_7d = get_sale(7) or 0.0
    sales_lag_14d = get_sale(14) or 0.0
    sales_lag_30d = get_sale(30) or 0.0

    last_7 = [sales_by_date.get((ref - timedelta(days=i)).isoformat()) for i in range(1, 8)]
    last_30 = [sales_by_date.get((ref - timedelta(days=i)).isoformat()) for i in range(1, 31)]

    valid_7 = [v for v in last_7 if v is not None]
    valid_30 = [v for v in last_30 if v is not None]

    sales_rolling_mean_7d = sum(valid_7) / len(valid_7) if valid_7 else 0.0
    sales_rolling_mean_30d = sum(valid_30) / len(valid_30) if valid_30 else 0.0

    return {
        'sales_lag_7d': sales_lag_7d,
        'sales_lag_14d': sales_lag_14d,
        'sales_lag_30d': sales_lag_30d,
        'sales_rolling_mean_7d': sales_rolling_mean_7d,
        'sales_rolling_mean_30d': sales_rolling_mean_30d,
    }


def record_sale(store_id: str, item_id: str, date_str: str, sales: float, price: float = None, promo: int = None):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO sales (date, store_id, item_id, sales, price, promo)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (date, store_id, item_id)
        DO UPDATE SET sales = EXCLUDED.sales, price = EXCLUDED.price, promo = EXCLUDED.promo
    """, (date_str, store_id, item_id, sales, price, promo))
    conn.commit()
    cur.close()
    conn.close()
