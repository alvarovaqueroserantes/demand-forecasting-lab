# Demand Forecasting Lab

> Hybrid ensemble forecasting for inventory and stock levels, with calibrated intervals and LLM agents that explain the forecast.

![domain](https://img.shields.io/badge/domain-Forecasting-0A66C2)
![status](https://img.shields.io/badge/status-portfolio-555)
![license](https://img.shields.io/badge/license-see%20LICENSE-blue)

**Domain:** Forecasting · Multi-agent LLM  ·  **Topics:** `forecasting` `time-series` `ensemble` `conformal-prediction` `llm-agents`

---

## 1. Problem

Inventory planners need weekly forecasts they can trust and understand, not a single black-box number.

## 2. Approach

Ensemble of Prophet, LSTM, gradient boosting and a naive baseline; conformal calibration for prediction intervals; five specialised LLM agents analyse results and produce recommendations; Streamlit dashboard on top.

## 3. Architecture

```mermaid
flowchart LR
  D[Sales / stock history] --> FE[Feature engineering]
  FE --> M1[Prophet] & M2[LSTM] & M3[Gradient boosting] & M4[Naive]
  M1 & M2 & M3 & M4 --> EN[Ensemble + conformal intervals]
  EN --> AG[LLM analysis agents]
  AG --> UI[Streamlit dashboard + reports]
```

## 4. Key capabilities

- 1–6 week horizons
- Conformal prediction intervals
- Model comparison against a naive baseline
- Agent-written analysis and recommendations

## 5. Tech stack

Python · Prophet · TensorFlow/Keras · scikit-learn/LightGBM · Streamlit · LLM APIs

## 6. Quickstart

```bash
pip install -r requirements.txt
python check_setup.py
streamlit run frontend/app.py   # load a CSV with date, item, stock columns
```

## 7. Project structure

| Path | Purpose |
|---|---|
| `src/` | Models, ensemble, agents |
| `frontend/` | Streamlit app |
| `docs/` | Documentation |

## 8. Design decisions

- Always report the naive baseline so gains are honest.
- Intervals before point forecasts.

## 9. Status & data policy

Prototype. Use any public retail dataset (e.g. Kaggle retail inventory) to try it.

This repository is **data-agnostic**: it contains no client data, personal data, credentials or proprietary
datasets. Inputs are supplied by the user at runtime and are never committed.

## 10. Author & license

Built by **[Álvaro Vaquero Serantes](https://github.com/alvarovaqueroserantes)** — physicist turned AI solutions
engineer (AI FDE · AI Engineer · AI Solutions Architect).

License: see LICENSE. Detailed legacy documentation: [`docs/overview.md`](docs/overview.md).
