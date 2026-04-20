"""
Benchmark de algoritmos de ML para previsão de demanda.
Compara: Regressão Linear, Random Forest e XGBoost.
Salva resultados em benchmark_results/ (métricas + gráficos).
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

le_store = LabelEncoder()
le_item = LabelEncoder()
df['store_encoded'] = le_store.fit_transform(df['store_id'])
df['item_encoded'] = le_item.fit_transform(df['item_id'])

features = ['store_encoded', 'item_encoded', 'price', 'promo', 'weekday', 'month']
X = df[features]
y = df['sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Treino: {len(X_train)} | Teste: {len(X_test)}\n")

# --- Definir modelos ---
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1),
    'XGBoost': XGBRegressor(n_estimators=100, max_depth=8, learning_rate=0.1, random_state=42, n_jobs=-1),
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
    # MAPE calculado apenas onde vendas > 0 (evita divisão por zero)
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
    joblib.dump(model, os.path.join(OUTPUT_DIR, f'{name.lower().replace(" ", "_")}.pkl'))

    # Gráfico Real vs Previsto por modelo
    sample_idx = np.random.RandomState(42).choice(len(y_test), size=500, replace=False)
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test.iloc[sample_idx].values, y_pred[sample_idx], alpha=0.5, s=10)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Vendas Reais')
    plt.ylabel('Vendas Previstas')
    plt.title(f'{name} — Real vs Previsto (MAE: {mae:.2f})')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{name.lower().replace(" ", "_")}.png'), dpi=150)
    plt.close()

# --- Tabela comparativa ---
print("\n" + "=" * 65)
print("RESULTADO COMPARATIVO")
print("=" * 65)
df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))
df_results.to_csv(os.path.join(OUTPUT_DIR, 'comparativo.csv'), index=False)

# --- Gráfico comparativo de MAE ---
plt.figure(figsize=(8, 5))
colors = ['#4c72b0', '#55a868', '#c44e52']
bars = plt.bar(df_results['Modelo'], df_results['MAE'], color=colors)
for bar, val in zip(bars, df_results['MAE']):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
             str(val), ha='center', va='bottom', fontweight='bold')
plt.ylabel('MAE (menor = melhor)')
plt.title('Comparativo de MAE por Algoritmo')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'comparativo_mae.png'), dpi=150)
plt.close()

# --- Gráfico comparativo de R² ---
plt.figure(figsize=(8, 5))
bars = plt.bar(df_results['Modelo'], df_results['R²'], color=colors)
for bar, val in zip(bars, df_results['R²']):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             str(val), ha='center', va='bottom', fontweight='bold')
plt.ylabel('R² (maior = melhor)')
plt.title('Comparativo de R² por Algoritmo')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'comparativo_r2.png'), dpi=150)
plt.close()

# --- Gráfico comparativo de MAPE ---
plt.figure(figsize=(8, 5))
bars = plt.bar(df_results['Modelo'], df_results['MAPE (%)'], color=colors)
for bar, val in zip(bars, df_results['MAPE (%)']):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             f'{val}%', ha='center', va='bottom', fontweight='bold')
plt.ylabel('MAPE % (menor = melhor)')
plt.title('Comparativo de MAPE por Algoritmo')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'comparativo_mape.png'), dpi=150)
plt.close()

print(f"\nResultados salvos em: {OUTPUT_DIR}/")
print("Arquivos: comparativo.csv, comparativo_mae/r2/mape.png + gráficos individuais")
