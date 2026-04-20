"""Importa o CSV de vendas para o PostgreSQL."""

import pandas as pd
import psycopg2
from io import StringIO
import os
import time
from db import DB_CONFIG, init_db

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'retail_sales_dataset.csv')

init_db()

conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()

# Limpar tabela antes de importar
cur.execute("TRUNCATE TABLE sales")
conn.commit()

print("Importando CSV para PostgreSQL...")
start = time.time()
total = 0

for chunk in pd.read_csv(DATA_PATH, chunksize=100_000):
    chunk = chunk[['date', 'store_id', 'item_id', 'sales', 'price', 'promo']]

    # COPY é muito mais rápido que INSERT
    buffer = StringIO()
    chunk.to_csv(buffer, index=False, header=False, sep='\t')
    buffer.seek(0)
    cur.copy_from(buffer, 'sales', sep='\t', columns=['date', 'store_id', 'item_id', 'sales', 'price', 'promo'])
    conn.commit()

    total += len(chunk)
    print(f"  {total:,} linhas importadas...")

cur.execute("SELECT COUNT(*) FROM sales")
count = cur.fetchone()[0]
cur.close()
conn.close()

elapsed = time.time() - start
print(f"\nImportação concluída em {elapsed:.1f}s")
print(f"Total no banco: {count:,} linhas")
