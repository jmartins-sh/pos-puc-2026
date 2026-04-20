# TCC - Plataforma de IA para Previsão de Demanda

## Objetivo

Sistema completo capaz de:
- Treinar modelo de ML com dataset real (4.5M linhas, 50 lojas, 50 itens)
- Prever demanda de produtos
- Expor previsões via arquitetura FastAPI + API .NET
- Rodar localmente (Docker como melhoria futura)

---

## Arquitetura

```
[Dataset CSV] → [ML Python] → [Modelo .pkl] → [FastAPI] → [API .NET] → [Cliente]
                                                (porta 8000)  (porta 5000)
```

---

## Dataset

Arquivo: `data/retail_sales_dataset.csv`
- ~4.5M linhas
- Período: 2019-01-01 a 2023-12-31
- Colunas: date, store_id, item_id, sales, price, promo, weekday, month
- 50 lojas, 50 itens

---

## Estrutura do Projeto

```
projeto-puc/
├── machine-learning/
│   ├── train.py          # Treina modelo e salva model.pkl
│   ├── predict.py         # Função de previsão reutilizável
│   ├── app.py             # FastAPI servindo previsões
│   ├── requirements.txt
│   └── venv/
│
├── api/
│   ├── DemandAPI/
│   │   ├── DemandAPI.csproj
│   │   ├── Program.cs
│   │   └── Controllers/
│   │       └── PredictController.cs
│   │
│
├── data/
│   └── retail_sales_dataset.csv
│
└── PLAN.MD
```

---

## FASE 1 — Treinamento do Modelo

- Ler dataset com pandas
- Features: store_id, item_id, price, promo, weekday, month
- Encoding: LabelEncoder para store_id e item_id
- Modelo: RandomForestRegressor
- Métrica: MAE
- Salvar: model.pkl + encoders

---

## FASE 2 — Visualização

- Gráfico Real vs Previsto (matplotlib)
- Salvar como imagem para evidência do TCC

---

## FASE 3 — FastAPI (Microserviço Python)

- Endpoint POST /predict
- Input: month, weekday, store_id, item_id, price, promo
- Output: predicted_sales
- Porta: 8000

---

## FASE 4 — API .NET

- Projeto WebAPI .NET
- Endpoint GET /api/predict
- Consome FastAPI via HttpClient
- Porta: 5000

---

## FASE 5 — Testes e Validação

- Previsão retorna valor válido
- API .NET responde corretamente
- Modelo carrega corretamente
- Coletar métricas (MAE) e prints para TCC

---

## Melhorias futuras (pós-entrega)

- Docker Compose (ml + api)
- Mais modelos (XGBoost)
- Frontend Angular
- Deploy em cloud

---

## Critério de sucesso

- Modelo treinado com MAE aceitável
- FastAPI servindo previsões
- API .NET consumindo FastAPI
- Evidências para o TCC prontas
