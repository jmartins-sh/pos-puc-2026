"""
Benchmark V2 — Features otimizadas + Tuning de hiperparâmetros.
Compara: Linear Regression, Random Forest, XGBoost (base), XGBoost (tunado).
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import joblib
import os
import time

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'retail_sales_dataset.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'benchmark_results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Carregar e preparar dados ---
print("Carregando dataset...")
df = pd.read_csv(DATA_PATH)

# Encoders
le_store = LabelEncoder()
le_item = LabelEncoder()
df['store_encoded'] = le_store.fit_transform(df['store_id'])
df['item_encoded'] = le_item.fit_transform(df['item_id'])

# --- Novas features ---
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df['day'] = df['date'].dt.day
df['is_weekend'] = (df['weekday'] >= 6).astype(int)
df['price_x_promo'] = df['price'] * df['promo']

features = [
    'store_encoded', 'item_encoded', 'price', 'promo', 'weekday', 'month',
    'year', 'day', 'is_weekend', 'price_x_promo',
]

print(f"Features V2: {features}")

X = df[features]
y = df['sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Treino: {len(X_train)} | Teste: {len(X_test)}\n")

# --- Modelos ---
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1),
    'XGBoost': XGBRegressor(n_estimators=100, max_depth=8, learning_rate=0.1, random_state=42, n_jobs=-1),
    'XGBoost (tunado)': XGBRegressor(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    ),
}

# --- Treinar e avaliar ---
results = []

for name, model in models.items():
    print(f"Treinando {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mask = y_test > 0
    mape = mean_absolute_percentage_error(y_test[mask], y_pred[mask]) * 100

    results.append({
        'Modelo': name,
        'MAE': round(mae, 2),
        'RMSE': round(rmse, 2),
        'R²': round(r2, 4),
        'MAPE (%)': round(mape, 2),
        'Tempo (s)': round(train_time, 1),
    })

    print(f"  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}  MAPE={mape:.2f}%  Tempo={train_time:.1f}s")

    # Salvar modelo
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(model, os.path.join(OUTPUT_DIR, f'v2_{safe_name}.pkl'))

    # Gráfico Real vs Previsto
    sample_idx = np.random.RandomState(42).choice(len(y_test), size=500, replace=False)
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test.iloc[sample_idx].values, y_pred[sample_idx], alpha=0.5, s=10)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Vendas Reais')
    plt.ylabel('Vendas Previstas')
    plt.title(f'{name} — Real vs Previsto (MAE: {mae:.2f})')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'v2_{safe_name}.png'), dpi=150)
    plt.close()

# --- Tabela comparativa ---
print("\n" + "=" * 75)
print("RESULTADO COMPARATIVO — V2 (Features Otimizadas)")
print("=" * 75)
df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))
df_results.to_csv(os.path.join(OUTPUT_DIR, 'comparativo_v2.csv'), index=False)

# --- Gráficos comparativos ---
colors = ['#4c72b0', '#55a868', '#c44e52', '#dd8452']

for metric, label, filename, offset in [
    ('MAE', 'MAE (menor = melhor)', 'comparativo_v2_mae.png', 0.1),
    ('R²', 'R² (maior = melhor)', 'comparativo_v2_r2.png', 0.005),
    ('MAPE (%)', 'MAPE % (menor = melhor)', 'comparativo_v2_mape.png', 0.3),
]:
    plt.figure(figsize=(9, 5))
    bars = plt.bar(df_results['Modelo'], df_results[metric], color=colors)
    for bar, val in zip(bars, df_results[metric]):
        fmt = f'{val}%' if 'MAPE' in metric else str(val)
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + offset,
                 fmt, ha='center', va='bottom', fontweight='bold')
    plt.ylabel(label)
    plt.title(f'Comparativo V2 — {metric}')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close()

print(f"\nResultados salvos em: {OUTPUT_DIR}/")
