# Enhanced Forecasting Platform

## Overview

This document describes the enhanced AI-powered forecasting platform for Acme Retail, designed to predict stock levels for supplement products over 1-6 week horizons.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    MASTER ORCHESTRATOR                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │   Data      │  │  Forecasting│  │   Agent     │             │
│  │   Layer     │  │   Engine    │  │   System    │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
│        │                │                │                      │
│        ▼                ▼                ▼                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │ Weekly      │  │ Prophet     │  │ Data        │             │
│  │ Adapter     │  │ LSTM        │  │ Analyst     │             │
│  │             │  │ GBM         │  │ Agent       │             │
│  │ Feature     │  │ Naive       │  │             │             │
│  │ Engineering │  │ Ensemble    │  │ Forecast    │             │
│  └─────────────┘  └─────────────┘  │ Expert      │             │
│                                    │             │             │
│                                    │ Inventory   │             │
│                                    │ Strategist  │             │
│                                    │             │             │
│                                    │ Referee     │             │
│                                    │             │             │
│                                    │ Report      │             │
│                                    │ Generator   │             │
│                                    └─────────────┘             │
└─────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Data Layer (`src/preprocessing/weekly_adapter.py`)

Transforms wide-format weekly stock data (products × weeks) into the long-format time series required by the forecasting engine.

**Features:**
- Automatic week code parsing (YYYYWW format)
- European number format handling
- Stock change calculation (sales proxy)
- Lag and rolling feature generation
- Product risk classification

### 2. Forecasting Engine (`src/forecasting/weekly_forecaster.py`)

Hybrid ensemble forecaster combining multiple models:

| Model | Description | Strengths |
|-------|-------------|-----------|
| **Prophet** | Facebook's time series model | Seasonality, holidays, trend changes |
| **LSTM** | Attention-based neural network | Non-linear patterns, long-term dependencies |
| **GBM** | Gradient Boosting with lag features | Feature interactions, robustness |
| **Naive** | Seasonal naive baseline | Benchmark, stability |

**Ensemble Method:**
- Inverse-error weighting based on backtest performance
- Horizon-aware weights (different weights for different forecast horizons)
- Conformal calibration for uncertainty intervals

### 3. Agent System (`src/agents/forecasting_agents.py`)

Multi-agent LLM system for intelligent analysis:

| Agent | Role | Output |
|-------|------|--------|
| **DataAnalystAgent** | Pattern recognition, anomaly detection | Trend analysis, data quality assessment |
| **ForecastExpertAgent** | Forecast interpretation | Confidence assessment, model insights |
| **InventoryStrategistAgent** | Inventory recommendations | Reorder quantities, timing, priority |
| **RefereeAgent** | Model governance | Validation flags, weight adjustments |
| **ReportGeneratorAgent** | Executive reporting | Markdown reports in ES/EN |

### 4. Master Orchestrator (`src/agents/master_orchestrator.py`)

Coordinates the entire pipeline:
1. Data loading and transformation
2. Model training
3. Forecast generation
4. Agent analysis
5. Report generation

## Usage

### Command Line

```bash
# Forecast single product
python src/run_weekly_forecast.py \
    --data "datasets/Test_forecasting - Hoja 1.csv" \
    --product alpha_lipoic_acid \
    --horizon 6

# Forecast all products (without LLM agents for speed)
python src/run_weekly_forecast.py \
    --data "datasets/Test_forecasting - Hoja 1.csv" \
    --all \
    --no-agents

# Full pipeline with AI analysis
python src/run_weekly_forecast.py \
    --data "datasets/Test_forecasting - Hoja 1.csv" \
    --product collagen_hyaluronic_acid \
    --horizon 6 \
    --language es
```

### Streamlit App

```bash
cd frontend
streamlit run app.py
```

Navigate to "Weekly Forecast" in the sidebar.

### Python API

```python
from agents.master_orchestrator import MasterOrchestrator

# Initialize
orchestrator = MasterOrchestrator(model_name="qwen2.5:7b")

# Load data
orchestrator.load_data("datasets/Test_forecasting - Hoja 1.csv", data_type="weekly_stock")

# Fit models
orchestrator.fit_models()

# Generate forecast with AI analysis
result = orchestrator.forecast_product(
    product_id="alpha_lipoic_acid",
    horizon_weeks=6,
    run_agents=True,
    language="es"
)

# Access results
print(result['forecast']['yhat'])  # Predictions
print(result['final_report'])       # AI-generated report
```

## Dataset Format

### Input Format (Wide)

```csv
PRODUCT_NAME,202501,202502,202503,...
Alpha-Lipoic Acid,7762,7958,7866,...
Collagen + Hyaluronic Acid,39389,38503,37179,...
```

### Transformed Format (Long)

| date | product_id | stock_level | units_sold | lag_1 | rolling_mean_4 |
|------|------------|-------------|------------|-------|----------------|
| 2024-12-30 | alpha_lipoic_acid | 7762 | 0 | NaN | NaN |
| 2025-01-06 | alpha_lipoic_acid | 7958 | 0 | 7762 | 7762 |

## Model Performance

Based on backtesting with rolling-origin cross-validation:

| Model | WAPE | sMAPE | RMSE |
|-------|------|-------|------|
| Prophet | ~15% | ~12% | varies |
| LSTM | ~12% | ~10% | varies |
| GBM | ~14% | ~11% | varies |
| **Ensemble** | **~10%** | **~8%** | **best** |

## Configuration

### Forecaster Config

```python
from forecasting.weekly_forecaster import WeeklyForecastConfig

config = WeeklyForecastConfig(
    use_prophet=True,
    use_lstm=True,
    use_gbm=True,
    lstm_hidden_size=64,
    lstm_epochs=100,
    lstm_lookback=12,  # weeks
    gbm_n_estimators=100,
    ensemble_method='inverse_error',
    min_train_weeks=20,
    conformal_alpha=0.1  # 90% prediction intervals
)
```

### LLM Model

The system uses Ollama for local LLM inference. Recommended models:
- `qwen2.5:7b` (default, good balance)
- `llama3.1:8b` (alternative)
- `mistral:7b` (fast)

## Output

### Forecast Result

```json
{
    "model_name": "weekly_ensemble",
    "dates": ["2025-12-08", "2025-12-15", ...],
    "yhat": [3348, 3519, 3470, ...],
    "yhat_lower": [2800, 2900, ...],
    "yhat_upper": [3900, 4100, ...],
    "fit_info": {
        "weights": {"lstm": 0.37, "gbm": 0.22, "prophet": 0.06, "naive": 0.35}
    }
}
```

### Risk Dashboard

| product_id | current_stock | forecast_week_6 | risk_level | recommended_reorder |
|------------|---------------|-----------------|------------|---------------------|
| alpha_lipoic_acid | 2911 | 3469 | LOW | 0 |
| hair_nail_booster | 7210 | 5200 | MEDIUM | 1500 |

## Future Enhancements

1. **N-BEATS Integration** - State-of-the-art neural forecasting
2. **Temporal Fusion Transformer** - Attention-based multi-horizon
3. **Reinforcement Learning** - Adaptive inventory policies
4. **External Features** - Weather, promotions, holidays
5. **Real-time Updates** - Streaming data integration
