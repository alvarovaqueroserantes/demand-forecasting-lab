# Source Code Documentation

## 🚀 Advanced Agentic Forecasting System

This project implements a **state-of-the-art ensemble forecasting system** that combines the power of:
- **LSTM (Long Short-Term Memory)**: Deep learning for quantitative time-series prediction
- **LLM (Qwen 2.5)**: Large language model for qualitative analysis and reasoning
- **Orchestrator Agent**: Intelligent coordination and synthesis of both approaches

## Architecture

### Core Components

#### 1. **Orchestrator Agent** (`agents/orchestrator.py`)
The brain of the system that:
- Parses natural language queries
- Coordinates LSTM and LLM experts
- Synthesizes a unified final report

#### 2. **LSTM Engine** (`forecasting/lstm_engine.py`)
PyTorch-based recursive forecasting:
- Day-by-day prediction where each forecast feeds into the next
- Automatic scaling and sequence preparation
- Robust training with dropout regularization

#### 3. **LLM Expert** (`agents/inventory_agent.py`)
Enhanced Qwen-based analysis:
- Incorporates LSTM predictions for context
- Provides qualitative insights and risk assessment
- Generates actionable recommendations

#### 4. **Supporting Modules**
- **preprocessing/**: Data loading (`loader.py`) and feature engineering (`features.py`)
- **utils/**: LLM client (`llm_client.py`) and inventory math (`inventory_math.py`)
- **forecasting/engine.py**: Legacy Prophet-based forecasting (kept for compatibility)

## Structure

```
src/
├── agents/
│   ├── orchestrator.py       # 🎯 Main orchestration logic
│   └── inventory_agent.py    # 🤖 LLM expert
├── forecasting/
│   ├── lstm_engine.py        # 🧠 LSTM recursive forecaster
│   └── engine.py             # Legacy Prophet engine
├── preprocessing/
│   ├── loader.py             # Data loading
│   └── features.py           # Feature engineering
├── utils/
│   ├── llm_client.py         # Ollama integration
│   └── inventory_math.py     # Inventory calculations
└── main.py                   # 🚀 Entry point
```

## Usage

### Command Line

Run the ensemble forecasting system:
```bash
python3 src/main.py
```

This will:
1. Load and preprocess data
2. For each product, run the Orchestrator
3. Generate LSTM predictions (recursive, day-by-day)
4. Generate LLM analysis
5. Synthesize a final report combining both
6. Save results to `results/agentic_forecast_report.md`

### Frontend (Streamlit)

The frontend is fully integrated with the new system:
```bash
streamlit run frontend/app.py
```

Navigate to the **Training** page to:
- Select products and forecast horizons
- Generate ensemble forecasts
- View LSTM + LLM predictions side-by-side
- Read the synthesized final report

## How It Works

### The Ensemble Flow

1. **User Query** (Natural Language)
   ```
   "Analyze sales for product P0001 for the next 30 days"
   ```

2. **Orchestrator** parses the query and extracts:
   - Product ID
   - Forecast horizon

3. **LSTM Engine** trains and predicts:
   - Trains on historical data
   - Recursively predicts day 1, appends to history
   - Predicts day 2 using updated history, and so on...

4. **LLM Expert** analyzes:
   - Reviews historical patterns
   - Considers LSTM predictions
   - Provides qualitative insights

5. **Orchestrator** synthesizes:
   - Combines LSTM quantitative forecasts
   - Integrates LLM qualitative reasoning
   - Generates a comprehensive final report

## Requirements

- **Python 3.8+**
- **PyTorch** (for LSTM)
- **Ollama** with `qwen2.5:7b` model
- **pandas, numpy, scikit-learn**

## Configuration

The system uses:
- **Model**: `qwen2.5:7b` (via Ollama)
- **LSTM Parameters**: 
  - Lookback: 30 days
  - Hidden size: 64
  - Layers: 2
  - Epochs: 100

These can be adjusted in the respective class constructors.

## Output

The system generates:
- **Markdown Report**: `results/agentic_forecast_report.md`
- **Structured Data**: Available in session state for frontend

Each report includes:
- Executive summary
- Detailed forecast (LSTM + LLM)
- Risk assessment
- Recommended actions

---

**Built with ❤️ for Acme Retail**
