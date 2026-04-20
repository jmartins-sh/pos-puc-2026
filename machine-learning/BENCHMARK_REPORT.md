# Relatório de Benchmark — Previsão de Demanda

## Dataset

- **Arquivo:** retail_sales_dataset.csv
- **Linhas:** 4.565.000
- **Período:** 2019-01-01 a 2023-12-31
- **Lojas:** 50 | **Itens:** 50
- **Split:** 80% treino / 20% teste

---

## V1 — Features Básicas

**Features utilizadas:** store_id, item_id, price, promo, weekday, month

| Modelo | MAE | RMSE | R² | MAPE (%) | Tempo (s) |
|--------|-----|------|----|----------|-----------|
| Linear Regression | 10.73 | 13.30 | 0.2137 | 52.58 | 0.4 |
| Random Forest | 4.89 | 6.57 | 0.8079 | 21.02 | 91.5 |
| XGBoost | 3.45 | 4.45 | 0.9120 | 15.38 | 13.5 |

---

## V2 — Features Otimizadas + Tuning

**Features adicionadas:** year, day (dia do mês), is_weekend, price_x_promo (interação)

**Tuning XGBoost:** n_estimators=300, max_depth=10, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8

| Modelo | MAE | RMSE | R² | MAPE (%) | Tempo (s) |
|--------|-----|------|----|----------|-----------|
| Linear Regression | 10.62 | 13.12 | 0.2342 | 51.80 | 0.8 |
| Random Forest | 4.78 | 6.44 | 0.8159 | 20.65 | 119.7 |
| XGBoost | 2.99 | 3.84 | 0.9344 | 13.83 | 13.6 |
| XGBoost (tunado) | 2.55 | 3.20 | 0.9544 | 12.25 | 53.4 |

---

## Evolução V1 → V2 (XGBoost tunado vs XGBoost V1)

| Métrica | V1 (XGBoost) | V2 (XGBoost tunado) | Melhoria |
|---------|-------------|---------------------|----------|
| MAE | 3.45 | 2.55 | -26.1% |
| RMSE | 4.45 | 3.20 | -28.1% |
| R² | 0.9120 | 0.9544 | +4.7% |
| MAPE | 15.38% | 12.25% | -3.13pp |

---

## V3 — Lag Features + Arquitetura Stateful

**Features adicionadas:** sales_lag_7d, sales_lag_14d, sales_lag_30d, sales_rolling_mean_7d, sales_rolling_mean_30d

**Banco de dados:** PostgreSQL (via Podman)

**Split:** Temporal — treino 2019-2022, teste 2023

| Modelo | MAE | RMSE | R² | MAPE (%) | Tempo (s) |
|--------|-----|------|----|----------|-----------|
| XGBoost (tunado + lags) | 2.54 | 3.18 | 0.9620 | 10.83 | 47.4 |

---

## Evolução V1 → V2 → V3

| Métrica | V1 (XGBoost base) | V2 (XGBoost tunado) | V3 (+lags) | Melhoria total |
|---------|-------------------|---------------------|------------|----------------|
| MAE | 3.45 | 2.55 | 2.54 | -26.4% |
| RMSE | 4.45 | 3.20 | 3.18 | -28.5% |
| R² | 0.9120 | 0.9544 | 0.9620 | +5.5% |
| MAPE | 15.38% | 12.25% | 10.83% | -4.55pp |

---

## Top Features (V3)

| Feature | Importância |
|---------|------------|
| promo | 63% |
| sales_lag_7d | 18% |
| sales_lag_14d | 9% |
| sales_rolling_mean_30d | 5% |
| sales_rolling_mean_7d | 1.5% |
| weekday | 1.3% |
| price_x_promo | 1.2% |

---

## Conclusão

- **Regressão Linear** não é adequada para este problema (R² = 0.23, MAPE > 50%).
- **Random Forest** é razoável (MAPE ~21%) mas lento (~120s).
- **XGBoost base com features V2** já supera o Random Forest em todas as métricas (MAPE 13.83%) e é 9x mais rápido.
- **XGBoost tunado (V2)** reduz o MAPE para **12.25%** com R² de 0.9544.
- **V3 com lag features** atinge MAPE de **10.83%**, R² de **0.9620**, com erro médio de **2.54 unidades**.
- A mudança para arquitetura **stateful** (PostgreSQL + consulta de histórico) permitiu a inclusão de lag features, que são o segundo fator mais importante do modelo (sales_lag_7d = 18%).
- Para atingir MAPE < 10%, opções futuras incluem: lag features mais granulares, features de sazonalidade (Fourier), ou modelos de séries temporais (LightGBM, LSTM).
