import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import matplotlib.pyplot as plt
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'retail_sales_dataset.csv')
MODEL_DIR = os.path.dirname(__file__)

print("Carregando dataset...")
df = pd.read_csv(DATA_PATH)
print(f"Dataset: {len(df)} linhas, {df.shape[1]} colunas")

# Encoders para colunas categóricas
le_store = LabelEncoder()
le_item = LabelEncoder()
df['store_encoded'] = le_store.fit_transform(df['store_id'])
df['item_encoded'] = le_item.fit_transform(df['item_id'])

# Features e target
features = ['store_encoded', 'item_encoded', 'price', 'promo', 'weekday', 'month']
X = df[features]
y = df['sales']

print(f"Features: {features}")
print(f"Amostras: {len(X)}")

# Split treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Treinar modelo (n_estimators reduzido para viabilidade com 4.5M linhas)
print("Treinando modelo RandomForest...")
model = RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Avaliar
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"MAE: {mae:.2f}")

# Salvar modelo e encoders
joblib.dump(model, os.path.join(MODEL_DIR, 'model.pkl'))
joblib.dump(le_store, os.path.join(MODEL_DIR, 'le_store.pkl'))
joblib.dump(le_item, os.path.join(MODEL_DIR, 'le_item.pkl'))
print("Modelo salvo: model.pkl, le_store.pkl, le_item.pkl")

# Gráfico Real vs Previsto (amostra de 500 pontos para visualização)
sample_idx = np.random.RandomState(42).choice(len(y_test), size=500, replace=False)
y_test_sample = y_test.iloc[sample_idx].values
y_pred_sample = y_pred[sample_idx]

plt.figure(figsize=(10, 6))
plt.scatter(y_test_sample, y_pred_sample, alpha=0.5, s=10)
plt.plot([y_test_sample.min(), y_test_sample.max()],
         [y_test_sample.min(), y_test_sample.max()], 'r--', lw=2)
plt.xlabel('Vendas Reais')
plt.ylabel('Vendas Previstas')
plt.title(f'Real vs Previsto (MAE: {mae:.2f})')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'real_vs_previsto.png'), dpi=150)
print("Gráfico salvo: real_vs_previsto.png")

# Feature importance
importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(8, 5))
importance.plot(kind='barh')
plt.title('Importância das Features')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'feature_importance.png'), dpi=150)
print("Gráfico salvo: feature_importance.png")

print("\nTreinamento concluído com sucesso!")
