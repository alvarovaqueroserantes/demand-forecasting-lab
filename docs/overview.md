# Acme Retail - AI Forecasting Platform

## Overview

Production-grade **AI-powered forecasting platform** for inventory and stock level predictions. Combines state-of-the-art machine learning models with LLM-powered analysis and reporting.

## Features

- **Hybrid Ensemble Forecasting**: Prophet + LSTM + Gradient Boosting + Naive baseline
- **Multi-Agent AI System**: 5 specialized LLM agents for analysis and recommendations
- **Weekly Stock Predictions**: 1-6 week forecast horizons
- **Uncertainty Quantification**: Conformal calibration for reliable prediction intervals
- **Streamlit Dashboard**: Professional UI for forecasting and analysis

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Verify setup
python3 check_setup.py

# Run Streamlit app
cd frontend && streamlit run app.py
```

## Project Structure

```
├── datasets/              # Data files
│   └── Test_forecasting - Hoja 1.csv  # Weekly stock data
├── src/
│   ├── agents/            # LLM agents and orchestrators
│   ├── forecasting/       # ML/DL forecasting engines
│   ├── preprocessing/     # Data transformation
│   └── utils/             # Utilities
├── frontend/              # Streamlit application
├── docs/                  # Documentation
└── results/               # Generated reports
```

## Usage

### Streamlit App

```bash
cd frontend && streamlit run app.py
```

Navigate to **Weekly Forecast** for stock predictions.

### Command Line

```bash
# Single product forecast
python3 src/run_weekly_forecast.py \
    --data "datasets/Test_forecasting - Hoja 1.csv" \
    --product alpha_lipoic_acid \
    --horizon 6

# All products (fast mode)
python3 src/run_weekly_forecast.py \
    --data "datasets/Test_forecasting - Hoja 1.csv" \
    --all --no-agents
```

### Python API

```python
from agents.master_orchestrator import MasterOrchestrator

orchestrator = MasterOrchestrator(model_name="qwen2.5:7b")
orchestrator.load_data("datasets/Test_forecasting - Hoja 1.csv", data_type="weekly_stock")
orchestrator.fit_models()

result = orchestrator.forecast_product("alpha_lipoic_acid", horizon_weeks=6)
print(result['forecast']['yhat'])
```

## Models

| Model | Description |
|-------|-------------|
| Prophet | Seasonality and trend decomposition |
| LSTM | Attention-based neural network |
| GBM | Gradient boosting with lag features |
| Naive | Seasonal baseline |
| **Ensemble** | Weighted combination with learned weights |

## AI Agents

| Agent | Role |
|-------|------|
| DataAnalystAgent | Pattern recognition, anomaly detection |
| ForecastExpertAgent | Forecast interpretation |
| InventoryStrategistAgent | Reorder recommendations |
| RefereeAgent | Model governance and validation |
| ReportGeneratorAgent | Executive reports (ES/EN) |

## Requirements

- Python 3.8+
- PyTorch
- Prophet
- Ollama (for LLM agents)
- Streamlit

## License

Research and development project for Acme Retail.
