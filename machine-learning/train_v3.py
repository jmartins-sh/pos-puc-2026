"""
Treinamento V3 — XGBoost com lag features e split temporal.
Treina em 2019-2022, testa em 2023.
"""

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import joblib
import os
import time

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'retail_sales_dataset.csv')
MODEL_DIR = os.path.dirname(__file__)

print("Carregando dataset...")
df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])

# Encoders
le_store = LabelEncoder()
le_item = LabelEncoder()
df['store_encoded'] = le_store.fit_transform(df['store_id'])
df['item_encoded'] = le_item.fit_transform(df['item_id'])

# Features base
df['year'] = df['date'].dt.year
df['day'] = df['date'].dt.day
df['is_weekend'] = (df['weekday'] >= 6).astype(int)
df['price_x_promo'] = df['price'] * df['promo']

# Lag features (ordenar antes de calcular)
print("Calculando lag features...")
df = df.sort_values(['store_id', 'item_id', 'date']).reset_index(drop=True)

group = df.groupby(['store_id', 'item_id'])['sales']
df['sales_lag_7d'] = group.shift(7)
df['sales_lag_14d'] = group.shift(14)
df['sales_lag_30d'] = group.shift(30)
df['sales_rolling_mean_7d'] = group.transform(lambda x: x.shift(1).rolling(7).mean())
df['sales_rolling_mean_30d'] = group.transform(lambda x: x.shift(1).rolling(30).mean())

# Dropar NaN (primeiros 30 dias de cada store-item)
before = len(df)
df = df.dropna()
print(f"Rows removidas por NaN: {before - len(df):,} ({(before - len(df)) / before * 100:.1f}%)")

# Split temporal: treino 2019-2022, teste 2023
train_mask = df['date'] < '2023-01-01'
test_mask = df['date'] >= '2023-01-01'

features = [
    'store_encoded', 'item_encoded', 'price', 'promo', 'weekday', 'month',
    'year', 'day', 'is_weekend', 'price_x_promo',
    'sales_lag_7d', 'sales_lag_14d', 'sales_lag_30d',
    'sales_rolling_mean_7d', 'sales_rolling_mean_30d',
]

X_train = df.loc[train_mask, features]
y_train = df.loc[train_mask, 'sales']
X_test = df.loc[test_mask, features]
y_test = df.loc[test_mask, 'sales']

print(f"\nFeatures: {features}")
print(f"Treino: {len(X_train):,} (2019-2022) | Teste: {len(X_test):,} (2023)")

# Treinar XGBoost tunado
print("\nTreinando XGBoost V3 (com lag features)...")
start = time.time()
model = XGBRegressor(
    n_estimators=300,
    max_depth=10,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)
train_time = time.time() - start

# Avaliar
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mask = y_test > 0
mape = mean_absolute_percentage_error(y_test[mask], y_pred[mask]) * 100

print(f"\n{'=' * 50}")
print(f"RESULTADOS V3 — XGBoost com Lag Features")
print(f"{'=' * 50}")
print(f"MAE:    {mae:.2f}")
print(f"RMSE:   {rmse:.2f}")
print(f"R²:     {r2:.4f}")
print(f"MAPE:   {mape:.2f}%")
print(f"Tempo:  {train_time:.1f}s")

# Salvar modelo e encoders
joblib.dump(model, os.path.join(MODEL_DIR, 'model_v3.pkl'))
joblib.dump(le_store, os.path.join(MODEL_DIR, 'le_store_v3.pkl'))
joblib.dump(le_item, os.path.join(MODEL_DIR, 'le_item_v3.pkl'))
print(f"\nModelo salvo: model_v3.pkl, le_store_v3.pkl, le_item_v3.pkl")

# --- Gráficos ---

# Real vs Previsto
sample_idx = np.random.RandomState(42).choice(len(y_test), size=500, replace=False)
plt.figure(figsize=(10, 6))
plt.scatter(y_test.iloc[sample_idx].values, y_pred[sample_idx], alpha=0.5, s=10)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Vendas Reais')
plt.ylabel('Vendas Previstas')
plt.title(f'V3 XGBoost + Lags — Real vs Previsto (MAE: {mae:.2f}, MAPE: {mape:.2f}%)')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'v3_real_vs_previsto.png'), dpi=150)
plt.close()

# Feature importance
importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(9, 7))
importance.plot(kind='barh')
plt.title('V3 — Importância das Features')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'v3_feature_importance.png'), dpi=150)
plt.close()

# Comparativo V1 vs V2 vs V3
versions = ['V1\n(base)', 'V2\n(+features\n+tuning)', 'V3\n(+lags)']
mapes = [15.38, 12.25, round(mape, 2)]
colors = ['#4c72b0', '#55a868', '#c44e52']

plt.figure(figsize=(8, 5))
bars = plt.bar(versions, mapes, color=colors)
for bar, val in zip(bars, mapes):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
             f'{val}%', ha='center', va='bottom', fontweight='bold')
plt.ylabel('MAPE % (menor = melhor)')
plt.title('Evolução do MAPE por Versão')
plt.axhline(y=10, color='gray', linestyle='--', alpha=0.5, label='Meta 10%')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'v3_evolucao_mape.png'), dpi=150)
plt.close()

print("Gráficos salvos: v3_real_vs_previsto.png, v3_feature_importance.png, v3_evolucao_mape.png")
print("\nTreinamento V3 concluído!")
